"""
IEEE 34节点配电网环境 - 方案2: 统一DRL框架，混合动作空间

关键修改:
1. 混合动作空间: PSH离散 + BESS连续
2. PSH节点改为34，BESS节点改为16和27
3. PSH定速运行，上下水库分别建模
4. 单一DRL智能体统一决策
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
import gym
from gym import spaces
import sys
import warnings

sys.path.append('/mnt/okcomputer/output/psh_scheme2')

from models.pumped_storage import PumpedStorageUnit, BatteryEnergyStorageSystem, PSHMode, PSHAction


class TensorPowerFlow:
    """改进的潮流计算 - 使用高斯-赛德尔迭代确保收敛"""

    def __init__(self, node_data: pd.DataFrame, line_data: pd.DataFrame):
        self.node_data = node_data
        self.line_data = line_data
        self.n_nodes = len(node_data)
        self.n_lines = len(line_data)

        self._build_admittance_matrix()

        self.node_types = node_data['type'].values
        self.slack_bus = np.where(self.node_types == 2)[0][0]
        self.pq_buses = np.where(self.node_types == 0)[0]

        self.v_max = node_data['Vmax'].values
        self.v_min = node_data['Vmin'].values

        self.base_mva = 1.0

    def _build_admittance_matrix(self):
        """构建节点导纳矩阵"""
        self.Ybus = np.zeros((self.n_nodes, self.n_nodes), dtype=complex)

        for _, line in self.line_data.iterrows():
            i = int(line['from_bus']) - 1
            j = int(line['to_bus']) - 1

            if i >= self.n_nodes or j >= self.n_nodes:
                continue

            r = line['r']
            x = line['x']

            if r == 0 and x == 0:
                continue

            z = complex(r, x)
            y = 1 / z

            self.Ybus[i, i] += y
            self.Ybus[j, j] += y
            self.Ybus[i, j] -= y
            self.Ybus[j, i] -= y

    def solve(self, P: np.ndarray, Q: np.ndarray, V0: Optional[np.ndarray] = None) -> Tuple[
        np.ndarray, np.ndarray, np.ndarray, bool]:
        """高斯-赛德尔法潮流计算"""
        if V0 is None:
            V = np.ones(self.n_nodes, dtype=complex)
        else:
            V = V0.astype(complex)

        theta = np.zeros(self.n_nodes)

        max_iter = 50
        tol = 1e-6
        converged = False

        pq_idx = self.pq_buses

        for iteration in range(max_iter):
            V_old = V.copy()

            for i in range(self.n_nodes):
                if i == self.slack_bus:
                    continue

                I_i = np.dot(self.Ybus[i, :], V)

                if self.Ybus[i, i] != 0:
                    if i in pq_idx:
                        S = complex(P[i], Q[i])
                        if abs(I_i) > 1e-10:
                            V_new = np.conj(S / np.conj(I_i))
                        else:
                            V_new = V[i]

                        V[i] = 0.2 * V[i] + 0.8 * V_new

            if np.max(np.abs(V - V_old)) < tol:
                converged = True
                break

        V_mag = np.abs(V)
        theta = np.angle(V)

        if np.any(V_mag > 2.0) or np.any(V_mag < 0.5) or np.isnan(V_mag).any():
            converged = False

        S_branch = self._calculate_branch_power(V)

        return V_mag, theta, S_branch, converged

    def _calculate_branch_power(self, V: np.ndarray) -> np.ndarray:
        """计算支路功率"""
        S_branch = np.zeros(self.n_lines, dtype=complex)

        for idx, (_, line) in enumerate(self.line_data.iterrows()):
            i = int(line['from_bus']) - 1
            j = int(line['to_bus']) - 1

            if i >= len(V) or j >= len(V):
                continue

            r = line['r']
            x = line['x']

            if r == 0 and x == 0:
                continue

            z = complex(r, x)
            I_branch = (V[i] - V[j]) / z
            S_branch[idx] = V[i] * np.conj(I_branch)

        return S_branch

    def check_voltage_violations(self, V: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """检查电压越限"""
        V = np.clip(V, 0.5, 1.5)

        v_upper_violation = V > self.v_max
        v_lower_violation = V < self.v_min

        v_violations = np.where(v_upper_violation | v_lower_violation)[0]

        v_violation_magnitude = np.zeros(self.n_nodes)
        v_violation_magnitude[v_upper_violation] = V[v_upper_violation] - self.v_max[v_upper_violation]
        v_violation_magnitude[v_lower_violation] = self.v_min[v_lower_violation] - V[v_lower_violation]

        return v_violations, v_violation_magnitude


class DistributionNetworkEnv(gym.Env):
    """
    配电网环境 - 方案2: 统一DRL框架，混合动作空间
    
    动作空间:
    - action[0]: PSH离散动作 (连续值[-1,1]映射到 {0:保持, 1:启动发电, 2:启动抽水, 3:停止})
    - action[1]: BESS1连续动作 [-1, 1]
    - action[2]: BESS2连续动作 [-1, 1]
    """

    def __init__(
            self,
            node_file: str,
            line_file: str,
            load_data: pd.DataFrame,
            price_data: pd.DataFrame,
            pv_data: Optional[pd.DataFrame] = None,
            psh_config: Optional[Dict] = None,
            bess_configs: Optional[List[Dict]] = None,
            time_step: float = 0.25,
            episode_length: int = 96
    ):
        super().__init__()

        self.node_data = pd.read_csv(node_file)
        self.line_data = pd.read_csv(line_file)

        self.n_nodes = len(self.node_data)
        self.time_step = time_step
        self.episode_length = episode_length

        self._validate_network_data()
        self.power_flow = TensorPowerFlow(self.node_data, self.line_data)

        self.load_data = load_data
        self.price_data = price_data
        self.pv_data = pv_data if pv_data is not None else pd.DataFrame()

        self._check_data_scale()
        self._init_energy_storages(psh_config, bess_configs)
        self._setup_spaces()

        self.current_step = 0
        self.current_time = 0
        self.episode_start_idx = 0

        self.voltage_history = []
        self.reward_history = []
        self.action_history = []

        self.max_load = 500.0
        self.max_price = 100.0

        self.last_action = np.zeros(self.action_dim)
        self.emergency_count = 0

    def _validate_network_data(self):
        """验证网络数据合理性"""
        for _, line in self.line_data.iterrows():
            r, x = line['r'], line['x']
            if r < 0 or x < 0:
                warnings.warn(f"线路 {line['from_bus']}-{line['to_bus']} 阻抗为负！")
            if r > 10 or x > 10:
                warnings.warn(f"线路 {line['from_bus']}-{line['to_bus']} 阻抗过大")

    def _check_data_scale(self):
        """自动检测并转换数据单位"""
        load_max = self.load_data.values.max()
        if load_max > 1000:
            print(f"检测到负荷数据单位为kW，自动转换为MW")
            self.load_data = self.load_data / 1000.0

        if not self.pv_data.empty:
            pv_max = self.pv_data.values.max()
            if pv_max > 1000:
                print(f"检测到光伏数据单位为kW，自动转换为MW")
                self.pv_data = self.pv_data / 1000.0

    def _init_energy_storages(self, psh_config: Optional[Dict], bess_configs: Optional[List[Dict]]):
        """初始化储能系统"""
        # PSH配置 - 节点34，定速运行，上下水库
        if psh_config is None:
            psh_config = {
                'unit_id': 1,
                'node_id': 34,
                'rated_generation_power': 5.0,
                'rated_pumping_power': 5.0,
                'upper_reservoir_capacity': 30.0,
                'lower_reservoir_capacity': 30.0,
                'upper_reservoir_min': 3.0,
                'lower_reservoir_min': 3.0,
                'generation_efficiency': 0.85,
                'pumping_efficiency': 0.85,
                'initial_upper_soc': 0.5,
                'initial_lower_soc': 0.5,
                'max_daily_cycles': 4,
                'min_operation_duration': 8,
                'max_operation_duration': 24,
            }

        # BESS配置 - 节点16和27
        if bess_configs is None:
            bess_configs = [
                {
                    'unit_id': 2,
                    'node_id': 16,
                    'max_power': 2.0,
                    'capacity': 4.0,
                    'min_soc': 0.2,
                    'max_soc': 0.9,
                    'charge_efficiency': 0.95,
                    'discharge_efficiency': 0.95,
                    'initial_soc': 0.5,
                    'ramp_rate_limit': 1.0
                },
                {
                    'unit_id': 3,
                    'node_id': 27,
                    'max_power': 2.0,
                    'capacity': 4.0,
                    'min_soc': 0.2,
                    'max_soc': 0.9,
                    'charge_efficiency': 0.95,
                    'discharge_efficiency': 0.95,
                    'initial_soc': 0.5,
                    'ramp_rate_limit': 1.0
                }
            ]

        self.psh = PumpedStorageUnit(**psh_config, time_step=self.time_step)
        self.bess_units = []
        for config in bess_configs:
            self.bess_units.append(BatteryEnergyStorageSystem(**config, time_step=self.time_step))

        self.n_bess = len(self.bess_units)

    def _setup_spaces(self):
        """设置状态空间和动作空间"""
        # 状态维度: 34节点负荷 + 电价 + PSH状态(6维) + 2*BESS状态(各2维) + 时间
        self.state_dim = 46
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(self.state_dim,),
            dtype=np.float32
        )

        # 动作维度: 3 (PSH + BESS1 + BESS2)
        self.action_dim = 3
        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(self.action_dim,),
            dtype=np.float32
        )

    def _discretize_psh_action(self, continuous_action: float) -> int:
        """
        将PSH连续动作离散化
        
        映射规则:
        - [-1.0, -0.5) -> 3 (STOP)
        - [-0.5, 0.0)  -> 0 (HOLD)
        - [0.0, 0.5)   -> 1 (START_GENERATE)
        - [0.5, 1.0]   -> 2 (START_PUMP)
        """
        if continuous_action < -0.5:
            return PSHAction.STOP
        elif continuous_action < 0.0:
            return PSHAction.HOLD
        elif continuous_action < 0.5:
            return PSHAction.START_GENERATE
        else:
            return PSHAction.START_PUMP

    def reset(self, start_idx: Optional[int] = None) -> np.ndarray:
        """重置环境"""
        if start_idx is None:
            max_start = len(self.load_data) - self.episode_length - 1
            self.episode_start_idx = np.random.randint(0, max(max_start, 1))
        else:
            self.episode_start_idx = start_idx

        self.current_step = 0
        self.current_time = self.episode_start_idx

        self.psh.reset()
        for bess in self.bess_units:
            bess.reset()

        self.voltage_history = []
        self.reward_history = []
        self.action_history = []
        self.last_action = np.zeros(self.action_dim)
        self.emergency_count = 0

        return self._get_state()

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, Dict]:
        """
        执行动作 - 混合动作空间
        
        Args:
            action: [psh_action, bess1_action, bess2_action]
                   psh_action: 连续值[-1,1]，映射到离散动作
                   bess1_action, bess2_action: 连续值[-1,1]
        """
        action = np.clip(action, -1.0, 1.0)

        # 紧急制动
        if self.emergency_count > 0:
            action = action * 0.1
            self.emergency_count -= 1

        self.action_history.append(action.copy())

        # 解析PSH动作 (连续->离散)
        psh_continuous = action[0]
        psh_discrete = self._discretize_psh_action(psh_continuous)
        
        # 执行PSH动作
        psh_power, psh_info = self.psh.step(psh_discrete)
        psh_info['action'] = psh_discrete
        psh_info['continuous_action'] = psh_continuous
        
        # 执行BESS动作 (连续)
        bess_powers = []
        bess_socs = []
        for i, bess in enumerate(self.bess_units):
            power, soc, info = bess.step(action[i + 1])
            bess_powers.append(power)
            bess_socs.append(soc)

        # 获取负荷数据
        load_p = self.load_data.iloc[self.current_time].values[:self.n_nodes]
        price = self.price_data.iloc[self.current_time]['price']

        # 光伏出力
        if not self.pv_data.empty:
            pv_p = self.pv_data.iloc[self.current_time].values[:self.n_nodes]
            net_load = load_p - pv_p
        else:
            net_load = load_p

        # 更新节点注入功率
        node_p = net_load.copy()

        # PSH功率注入 (节点34)
        psh_node_idx = self.psh.node_id - 1
        if psh_node_idx < self.n_nodes:
            node_p[psh_node_idx] -= psh_power

        # BESS功率注入 (节点16和27)
        for bess, power in zip(self.bess_units, bess_powers):
            bess_node_idx = bess.node_id - 1
            if bess_node_idx < self.n_nodes:
                node_p[bess_node_idx] -= power

        # 运行潮流计算
        node_q = np.zeros(self.n_nodes)
        V, theta, S_branch, converged = self.power_flow.solve(node_p, node_q)

        # 检查电压合理性
        voltage_reasonable = np.all((V > 0.5) & (V < 1.5))
        if not voltage_reasonable or not converged:
            self.emergency_count = 5
            V = np.clip(V, 0.5, 1.5)

        # 检查电压越限
        v_violations, v_violation_mag = self.power_flow.check_voltage_violations(V)

        # 计算奖励
        reward = self._calculate_reward(
            price, psh_power, bess_powers,
            v_violation_mag, converged and voltage_reasonable,
            psh_info['upper_soc'], psh_info['lower_soc'], 
            bess_socs, action
        )

        self.voltage_history.append(V.copy())
        self.reward_history.append(reward)
        self.last_action = action.copy()

        self.current_step += 1
        self.current_time += 1
        done = self.current_step >= self.episode_length

        next_state = self._get_state()

        info = {
            'voltage': V,
            'v_violations': v_violations,
            'v_violation_magnitude': np.sum(v_violation_mag),
            'v_violation_count': len(v_violations),
            'psh_power': psh_power,
            'psh_action': psh_discrete,
            'psh_continuous_action': psh_continuous,
            'psh_upper_soc': psh_info['upper_soc'],
            'psh_lower_soc': psh_info['lower_soc'],
            'psh_mode': psh_info['mode'],
            'psh_daily_cycles': psh_info['daily_cycles'],
            'bess_powers': bess_powers,
            'bess_socs': bess_socs,
            'converged': converged and voltage_reasonable,
            'price': price,
            'voltage_reasonable': voltage_reasonable
        }

        return next_state, reward, done, info

    def _get_state(self) -> np.ndarray:
        """获取当前状态"""
        load_p = self.load_data.iloc[self.current_time].values[:self.n_nodes]

        if not self.pv_data.empty:
            pv_p = self.pv_data.iloc[self.current_time].values[:self.n_nodes]
            net_load = load_p - pv_p
        else:
            net_load = load_p

        price = self.price_data.iloc[self.current_time]['price']

        # PSH状态 (6维)
        psh_state = self.psh.get_state()
        
        # BESS状态 (各2维)
        bess_states = []
        for bess in self.bess_units:
            bess_states.extend(bess.get_state())

        hour = (self.current_time % 96) / 96.0

        # 归一化
        max_load_mw = self.max_load / 1000.0
        net_load_norm = net_load / max_load_mw
        net_load_norm = np.clip(net_load_norm, -5, 5)
        price_norm = price / self.max_price

        state = np.concatenate([
            net_load_norm.astype(np.float32),
            [price_norm],
            psh_state,
            bess_states,
            [hour]
        ])

        return state

    def _calculate_reward(
            self,
            price: float,
            psh_power: float,
            bess_powers: List[float],
            v_violation_mag: np.ndarray,
            converged: bool,
            psh_upper_soc: float,
            psh_lower_soc: float,
            bess_socs: List[float],
            action: np.ndarray
    ) -> float:
        """计算奖励"""

        # 1. 能量套利收益
        psh_revenue = price * psh_power * self.time_step
        bess_revenue = sum(price * power * self.time_step for power in bess_powers)
        total_revenue = (psh_revenue + bess_revenue) * 1e-4

        # 2. 电压越限惩罚
        voltage_penalty = -500.0 * np.sum(v_violation_mag ** 2)

        # 3. 不收敛惩罚
        if not converged:
            convergence_penalty = -5000.0
        else:
            convergence_penalty = 0.0

        # 4. SOC软约束
        soc_penalty = 0.0
        
        if psh_upper_soc < 0.2:
            soc_penalty -= 10.0 * (0.2 - psh_upper_soc) ** 2
        elif psh_upper_soc > 0.9:
            soc_penalty -= 10.0 * (psh_upper_soc - 0.9) ** 2
            
        if psh_lower_soc < 0.2:
            soc_penalty -= 10.0 * (0.2 - psh_lower_soc) ** 2
        elif psh_lower_soc > 0.9:
            soc_penalty -= 10.0 * (psh_lower_soc - 0.9) ** 2

        for soc in bess_socs:
            if soc < 0.25:
                soc_penalty -= 5.0 * (0.25 - soc) ** 2
            elif soc > 0.85:
                soc_penalty -= 5.0 * (soc - 0.85) ** 2

        # 5. 动作平滑性
        smooth_penalty = -0.5 * np.sum((action - self.last_action) ** 2)

        # 总奖励
        reward = (total_revenue +
                  voltage_penalty +
                  convergence_penalty +
                  soc_penalty +
                  smooth_penalty)

        reward = np.clip(reward, -1000, 100)

        return float(reward)

    def render(self, mode='human'):
        """渲染"""
        if len(self.voltage_history) == 0:
            return
        latest_v = self.voltage_history[-1]
        print(f"Step: {self.current_step}, Voltage: [{np.min(latest_v):.4f}, {np.max(latest_v):.4f}], "
              f"PSH Upper SOC: {self.psh.upper_soc:.3f}, Lower SOC: {self.psh.lower_soc:.3f}, "
              f"Reward: {self.reward_history[-1]:.2f}")

    def get_storage_states(self) -> Dict:
        """获取所有储能系统的状态"""
        states = {
            'psh': {
                'upper_soc': self.psh.upper_soc,
                'lower_soc': self.psh.lower_soc,
                'power': self.psh.current_power,
                'mode': self.psh.current_mode,
                'daily_cycles': self.psh.daily_cycle_count
            },
            'bess': []
        }
        for bess in self.bess_units:
            states['bess'].append({
                'soc': bess.current_soc,
                'power': bess.current_power
            })
        return states
