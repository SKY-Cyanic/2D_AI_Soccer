import numpy as np
import pygame
import random
from config import Config

class SoccerEnvironment:
    """개선된 축구 환경 - 상대팀 AI와 공 물리 수정"""
    
    def __init__(self, render=False):
        self.config = Config()
        self.render = render
        self.screen = None
        self.clock = None
        self.font = None
        
        if self.render:
            self._init_renderer()
            
        self.reset()
    
    def _init_renderer(self):
        """렌더링 초기화"""
        pygame.init()
        self.screen = pygame.display.set_mode(
            (self.config.SCREEN_WIDTH, self.config.SCREEN_HEIGHT)
        )
        pygame.display.set_caption("AI 축구 학습 - 상대팀 AI 개선")
        self.clock = pygame.time.Clock()
        self.font = pygame.font.Font(None, 24)
        
        # 색상 정의
        self.colors = {
            'field': (0, 100, 0),
            'line': (200, 200, 200),
            'player': (0, 0, 255),      # 파란색 - 우리팀
            'opponent': (255, 0, 0),    # 빨간색 - 상대팀
            'ball': (255, 255, 255),    # 흰색 - 공
            'text': (255, 255, 255)
        }
    
    def reset(self):
        """환경 초기화"""
        # 초기 위치를 더 넓게 배치 (팀원 여러 명 지원)
        team_size = getattr(self.config, 'TEAM_SIZE', 4)
        # 포메이션: 우리팀은 왼쪽, 상대팀은 오른쪽에 배치
        self.team_positions = np.zeros((team_size, 2), dtype=np.float32)
        self.opponent_positions = np.zeros((team_size, 2), dtype=np.float32)
        y_spread = np.linspace(-15, 15, team_size)
        for i in range(team_size):
            self.team_positions[i] = np.array([-30.0 + i * 0.5, y_spread[i]], dtype=np.float32)
            self.opponent_positions[i] = np.array([30.0 - i * 0.5, y_spread[::-1][i]], dtype=np.float32)

        # 편의 변수: 메인 플레이어/상대는 index 0
        self.player_pos = self.team_positions[0]
        self.opponent_pos = self.opponent_positions[0]

        self.ball_pos = np.array([0.0, 0.0], dtype=np.float32)        # 공 (가운데로 정렬)
        self.ball_velocity = np.array([0.0, 0.0], dtype=np.float32)     # 공 속도 추가
        
        self.steps = 0
        self.score = 0
        # 공 소유자: None 또는 'player'/'opponent' (팀 레벨) 및 보유자 인덱스
        self.ball_owner = None
        self.ball_owner_idx = None
        # 플레이어/상대 능력치 (간단한 스킬 값)
        # steal: 상대에서 공을 빼앗아올 확률에 영향을 주는 값
        # kick_power: 킥할 때 적용되는 힘 기본값
        # control: 공을 소유하고 있을 때 공을 붙잡는 능력(탈취 당할 확률 감소)
        self.player_stats = {'steal': 0.5, 'kick_power': 12.0, 'control': 0.6}
        self.opponent_stats = {'steal': 0.5, 'kick_power': 10.0, 'control': 0.5}

        # 패스 상태 (물리 기반 패스 구현)
        self.pass_in_progress = False
        self.pass_receiver_side = None
        self.pass_receiver_idx = None
        self.pass_velocity = np.array([0.0, 0.0], dtype=np.float32)

        # 포메이션/타깃 포지션: 각 선수의 기본 위치(스프레딩을 위해 사용)
        self.team_target_positions = self.team_positions.copy()
        self.opponent_target_positions = self.opponent_positions.copy()

        return self._get_state()
    
    def _get_state(self):
        """정규화된 상태 반환"""
        # 상태 벡터: 우리 팀 전체 포지션, 상대 팀 전체 포지션, 공 위치 (정규화)
        team_size = getattr(self.config, 'TEAM_SIZE', 4)
        state_list = []
        # 우리 팀 포지션
        for i in range(team_size):
            p = self.team_positions[i]
            state_list.append(p[0] / 40.0)
            state_list.append(p[1] / 30.0)
        # 상대 팀 포지션
        for i in range(team_size):
            p = self.opponent_positions[i]
            state_list.append(p[0] / 40.0)
            state_list.append(p[1] / 30.0)
        # 공 위치
        state_list.append(self.ball_pos[0] / 40.0)
        state_list.append(self.ball_pos[1] / 30.0)

        state = np.array(state_list, dtype=np.float32)
        return state
    
    def step(self, action):
        """환경 스텝 실행"""
        self.steps += 1
        
        # 1. 우리팀 플레이어 이동
        self._apply_player_action(action)
        # 1.5 팀원(나머지) 간단 AI 업데이트
        self._update_teammates_ai()
        
        # 2. 상대팀 AI 이동 (개선된 AI)
        self._apply_opponent_ai()
        
        # 3. 공 물리 업데이트 (개선된 물리)
        self._update_ball_physics()
        
        # 4. 공 소유권 업데이트
        self._update_ball_ownership()
        
        # 5. 보상 계산
        reward = self._calculate_reward()
        
        # 6. 종료 조건 확인
        done = self._check_done_condition(reward)
        
        # 7. 렌더링
        if self.render:
            if not self._render():
                done = True
        
        return self._get_state(), reward, done, {}
    
    def _apply_player_action(self, action):
        """우리팀 플레이어 행동 적용"""
        move_speed = 3.0

        # If configured, use scripted player behavior (overrides agent action)
        if getattr(self.config, 'SCRIPTED_PLAYER', False):
            self._scripted_player_behavior()
            # 경계 제한은 스크립트 내부/하단에서 처리하지만 안전하게 다시 적용
            self.player_pos[0] = np.clip(self.player_pos[0], -40.0, 40.0)
            self.player_pos[1] = np.clip(self.player_pos[1], -30.0, 30.0)
            return
        
        if action == 0:  # 위
            self.player_pos[1] += move_speed
        elif action == 1:  # 아래
            self.player_pos[1] -= move_speed
        elif action == 2:  # 좌측
            self.player_pos[0] -= move_speed
        elif action == 3:  # 우측
            self.player_pos[0] += move_speed
        elif action == 4:  # 킥
            # 킥은 공을 소유하고 있을 때만 확실하게 적용
            if self.ball_owner == 'player' and self._is_near_ball(self.player_pos):
                self._kick_ball(self.player_pos, kick_power=self.player_stats['kick_power'], is_player=True)
                # 킥하면 소유권 해제
                self.ball_owner = None
            else:
                # 공 근처인데 소유권이 없으면 킥 시도는 탈취 시도로 간주
                if self._is_near_ball(self.player_pos):
                    self._attempt_steal(attacker='player')
        elif action == 5:  # 패스
            # 패스: 공을 소유하고 있을 때 가장 가까운 동료에게 패스
            if self.ball_owner == 'player' and self.ball_owner_idx == 0 and self._is_near_ball(self.player_pos):
                team_size = getattr(self.config, 'TEAM_SIZE', 4)
                dists = np.linalg.norm(self.team_positions - self.player_pos, axis=1)
                # exclude self (index 0)
                dists[0] = 1e6
                recv = int(np.argmin(dists))
                # 즉시 패스: 공 소유자 변경
                self.ball_owner_idx = recv
                self.ball_owner = 'player'
                self.ball_pos = self.team_positions[recv].copy() + np.array([1.0, 0.0])
        elif action == 6:  # 태클(스틸 시도)
            # 가까우면 태클 시도
            if self._is_near_ball(self.player_pos):
                self._attempt_steal(attacker='player')

        # --- 자동 드리블/공격 행동: 플레이어가 공을 소유하면 적 골대(오른쪽, x=+40)를 향해 드리블
        # Note: scripted behavior now handles dribble/shot when enabled
        
        # 경계 제한
        self.player_pos[0] = np.clip(self.player_pos[0], -40.0, 40.0)
        self.player_pos[1] = np.clip(self.player_pos[1], -30.0, 30.0)
    
    def _apply_opponent_ai(self):
        """개선된 상대팀 AI"""
        # 1. 공과의 거리 계산
        dist_to_ball = np.linalg.norm(self.opponent_pos - self.ball_pos)
        
        # 2. 공을 향해 이동 (더 자연스러운 이동)
        if dist_to_ball > 5.0:  # 공과 멀리 떨어졌을 때만 이동
            direction_to_ball = self.ball_pos - self.opponent_pos
            if np.linalg.norm(direction_to_ball) > 0.1:
                direction_to_ball = direction_to_ball / np.linalg.norm(direction_to_ball)
                self.opponent_pos += direction_to_ball * 2.5  # 이동 속도 증가
        
        # 3. 공과 가까울 때 킥 (더 똑똑한 킥)
        if dist_to_ball < 6.0:
            # 상대가 공을 소유중이면 드리블하거나 골대로 킥
            if self.ball_owner == 'opponent':
                # 상대는 공을 소유하면 우리(왼쪽) 골대로 공격하도록 변경
                # 골대 방향으로 드리블하면서 가끔 슛을 시도
                goal_dir = np.array([-40.0, 0.0]) - self.opponent_pos
                if np.linalg.norm(goal_dir) > 0.1:
                    goal_dir = goal_dir / np.linalg.norm(goal_dir)
                    # 드리블 속도는 너무 빠르지 않게 제한
                    dribble_speed = 1.6
                    # 약간 플레이어를 피하는 보정 (옆으로 살짝 움직여 태클을 피함)
                    evade = self.opponent_pos - self.player_pos
                    if np.linalg.norm(evade) > 0.1:
                        evade = evade / np.linalg.norm(evade)
                        lateral = np.array([ -evade[1], evade[0] ]) * 0.3
                    else:
                        lateral = np.array([0.0, 0.0])
                    move_vec = goal_dir * dribble_speed + lateral
                    # 너무 멀리 가지 않도록 속도 벡터 크기 제한
                    max_move = 2.2
                    if np.linalg.norm(move_vec) > max_move:
                        move_vec = move_vec / np.linalg.norm(move_vec) * max_move
                    self.opponent_pos += move_vec
                # 가까이 왔고 슛 각이 나오면 가끔 슛 시도
                shot_chance = 0.35 if np.linalg.norm(self.opponent_pos - np.array([-40.0, 0.0])) < 25.0 else 0.12
                if random.random() < shot_chance:
                    goal_direction = np.array([-40.0, 0.0]) - self.ball_pos
                    if np.linalg.norm(goal_direction) > 0.1:
                        goal_direction = goal_direction / np.linalg.norm(goal_direction)
                        self._kick_ball(self.opponent_pos, kick_direction=goal_direction, kick_power=self.opponent_stats['kick_power'], is_player=False)
                        self.ball_owner = None
            else:
                # 일정 확률로 킥 (100% 킥하지 않음)
                if random.random() < 0.3:  # 30% 확률로 킥
                    # 우리 골대 방향으로 킥 (더 지능적인 방향)
                    goal_direction = np.array([-40.0, 0.0]) - self.ball_pos
                    if np.linalg.norm(goal_direction) > 0.1:
                        goal_direction = goal_direction / np.linalg.norm(goal_direction)
                        self._kick_ball(self.opponent_pos, kick_direction=goal_direction, kick_power=self.opponent_stats['kick_power'], is_player=False)
        
        # 4. 경계 제한
        self.opponent_pos[0] = np.clip(self.opponent_pos[0], -40.0, 40.0)
        self.opponent_pos[1] = np.clip(self.opponent_pos[1], -30.0, 30.0)

    def _scripted_player_behavior(self):
        """스크립트로 제어되는 파란(우리) 에이전트의 행동
        - 공이 없으면 공으로 이동
        - 공을 소유하면 오른쪽 골대로 드리블하고 가까우면 슛 시도
        """
        # 1) 공 쪽으로 이동
        dist_to_ball = np.linalg.norm(self.player_pos - self.ball_pos)
        if dist_to_ball > 3.5 and self.ball_owner != 'player':
            # 이동해서 공에 접근
            dir_to_ball = self.ball_pos - self.player_pos
            if np.linalg.norm(dir_to_ball) > 0.01:
                dir_to_ball = dir_to_ball / np.linalg.norm(dir_to_ball)
                self.player_pos += dir_to_ball * 2.2
            return

        # 2) 공 소유 시: 드리블/슛
        if self.ball_owner == 'player':
            goal_dir = np.array([40.0, 0.0]) - self.player_pos
            if np.linalg.norm(goal_dir) > 0.1:
                goal_dir = goal_dir / np.linalg.norm(goal_dir)
                dribble_speed = getattr(self.config, 'PLAYER_DRIBBLE_SPEED', 1.6)
                lateral_factor = getattr(self.config, 'PLAYER_LATERAL_FACTOR', 0.3)
                max_move = getattr(self.config, 'PLAYER_MAX_MOVE', 2.2)
                # 옆으로 도는 회피 벡터
                evade = self.player_pos - self.opponent_pos
                if np.linalg.norm(evade) > 0.1:
                    evade = evade / np.linalg.norm(evade)
                    lateral = np.array([-evade[1], evade[0]]) * lateral_factor
                else:
                    lateral = np.array([0.0, 0.0])
                move_vec = goal_dir * dribble_speed + lateral
                if np.linalg.norm(move_vec) > max_move:
                    move_vec = move_vec / np.linalg.norm(move_vec) * max_move
                self.player_pos += move_vec

            # 슛 확률
            close_chance = getattr(self.config, 'PLAYER_SHOT_CLOSE_CHANCE', 0.35)
            far_chance = getattr(self.config, 'PLAYER_SHOT_FAR_CHANCE', 0.12)
            shot_chance = close_chance if np.linalg.norm(self.player_pos - np.array([40.0, 0.0])) < 25.0 else far_chance
            if random.random() < shot_chance and self._is_near_ball(self.player_pos):
                goal_direction = np.array([40.0, 0.0]) - self.ball_pos
                if np.linalg.norm(goal_direction) > 0.1:
                    goal_direction = goal_direction / np.linalg.norm(goal_direction)
                    self._kick_ball(self.player_pos, kick_direction=goal_direction, kick_power=self.player_stats['kick_power'], is_player=True)
                    self.ball_owner = None
        else:
            # 공 근처에서 경합 시도
            if np.linalg.norm(self.player_pos - self.ball_pos) < 4.5:
                self._attempt_steal(attacker='player')

    def _update_teammates_ai(self):
        """나머지 팀원(인덱스 1..)과 상대 팀원들에 대한 간단한 룰 기반 행동"""
        team_size = getattr(self.config, 'TEAM_SIZE', 4)
        # 우리팀 나머지
        for i in range(1, team_size):
            pos = self.team_positions[i]
            # 만약 이 선수가 공을 가지고 있다면 골을 향해 이동
            if self.ball_owner == 'player' and self.ball_owner_idx == i:
                goal_dir = np.array([40.0, 0.0]) - pos
                if np.linalg.norm(goal_dir) > 0.1:
                    goal_dir = goal_dir / np.linalg.norm(goal_dir)
                    self.team_positions[i] += goal_dir * 1.4
                continue

            # 공이 없으면 공으로 접근
            dist = np.linalg.norm(pos - self.ball_pos)
            if self.ball_owner is None:
                if dist > 2.0:
                    dir_to_ball = self.ball_pos - pos
                    if np.linalg.norm(dir_to_ball) > 0.01:
                        dir_to_ball = dir_to_ball / np.linalg.norm(dir_to_ball)
                        self.team_positions[i] += dir_to_ball * 1.8
            else:
                # 다른 동료가 공을 가지고 있으면 서포트 위치로 이동
                if self.ball_owner == 'player' and self.ball_owner_idx is not None and self.ball_owner_idx != i:
                    support_target = self.team_positions[self.ball_owner_idx] + np.array([3.0, 0.0])
                    dir_to_support = support_target - pos
                    if np.linalg.norm(dir_to_support) > 0.01:
                        dir_to_support = dir_to_support / np.linalg.norm(dir_to_support)
                        self.team_positions[i] += dir_to_support * 1.2

        # 상대팀 나머지
        for i in range(1, team_size):
            pos = self.opponent_positions[i]
            if self.ball_owner == 'opponent' and self.ball_owner_idx == i:
                goal_dir = np.array([-40.0, 0.0]) - pos
                if np.linalg.norm(goal_dir) > 0.1:
                    goal_dir = goal_dir / np.linalg.norm(goal_dir)
                    self.opponent_positions[i] += goal_dir * 1.4
                continue

            dist = np.linalg.norm(pos - self.ball_pos)
            if self.ball_owner is None:
                if dist > 2.0:
                    dir_to_ball = self.ball_pos - pos
                    if np.linalg.norm(dir_to_ball) > 0.01:
                        dir_to_ball = dir_to_ball / np.linalg.norm(dir_to_ball)
                        self.opponent_positions[i] += dir_to_ball * 1.8
            else:
                if self.ball_owner == 'opponent' and self.ball_owner_idx is not None and self.ball_owner_idx != i:
                    support_target = self.opponent_positions[self.ball_owner_idx] + np.array([-3.0, 0.0])
                    dir_to_support = support_target - pos
                    if np.linalg.norm(dir_to_support) > 0.01:
                        dir_to_support = dir_to_support / np.linalg.norm(dir_to_support)
                        self.opponent_positions[i] += dir_to_support * 1.2
    
    def _update_ball_physics(self):
        """개선된 공 물리"""
        # 1. 패스 중이면 공을 패스 벡터로 이동시키고 수신/차단 처리
        if getattr(self, 'pass_in_progress', False):
            self.ball_pos += self.pass_velocity * 0.1
            # 단순 차단: 상대가 공과 매우 가까우면 차단되어 소유권이 넘어감
            if np.any(np.linalg.norm(self.opponent_positions - self.ball_pos, axis=1) < 1.0):
                idx = int(np.argmin(np.linalg.norm(self.opponent_positions - self.ball_pos, axis=1)))
                self.ball_owner = 'opponent'
                self.ball_owner_idx = idx
                self.pass_in_progress = False
                self.ball_velocity = np.array([0.0, 0.0])
            else:
                # 수신자 도달 체크
                if self.pass_receiver_side == 'player':
                    recv_pos = self.team_positions[self.pass_receiver_idx]
                else:
                    recv_pos = self.opponent_positions[self.pass_receiver_idx]
                if np.linalg.norm(self.ball_pos - recv_pos) < 1.5:
                    self.ball_owner = self.pass_receiver_side
                    self.ball_owner_idx = int(self.pass_receiver_idx)
                    self.pass_in_progress = False
                    self.ball_velocity = np.array([0.0, 0.0])

        # 2. 소유자가 있으면 공을 소유자 위치에 붙임(드리블)
        elif self.ball_owner == 'player' and self.ball_owner_idx is not None:
            owner_pos = self.team_positions[self.ball_owner_idx]
            self.ball_pos = owner_pos.copy() + np.array([1.0, 0.0])
            self.ball_velocity *= 0.3
        elif self.ball_owner == 'opponent' and self.ball_owner_idx is not None:
            owner_pos = self.opponent_positions[self.ball_owner_idx]
            self.ball_pos = owner_pos.copy() + np.array([-1.0, 0.0])
            self.ball_velocity *= 0.3
        else:
            # 3. 자유 경기: 공은 속도로 움직임
            self.ball_pos += self.ball_velocity * 0.1
        
        # 2. 마찰 적용 (속도 감소)
        self.ball_velocity *= 0.92  # 마찰 증가
        
        # 3. 경계 충돌 처리
        if abs(self.ball_pos[0]) > 38.0:  # 골대 근처에서만 반사
            self.ball_velocity[0] *= -0.7  # 반사 계수 감소
            self.ball_pos[0] = np.clip(self.ball_pos[0], -40.0, 40.0)
        
        if abs(self.ball_pos[1]) > 28.0:
            self.ball_velocity[1] *= -0.7
            self.ball_pos[1] = np.clip(self.ball_pos[1], -30.0, 30.0)
        
        # 4. 속도가 매우 느리면 완전히 멈춤
        if np.linalg.norm(self.ball_velocity) < 0.5:
            self.ball_velocity = np.array([0.0, 0.0])
    
    def _update_ball_ownership(self):
        """공 소유권 업데이트"""
        # 거리 기준으로 소유권 판단: 가장 가까운 우리팀 선수와 상대팀 선수 비교
        team_size = getattr(self.config, 'TEAM_SIZE', 4)
        team_dists = np.linalg.norm(self.team_positions - self.ball_pos, axis=1)
        opp_dists = np.linalg.norm(self.opponent_positions - self.ball_pos, axis=1)
        min_team_idx = int(np.argmin(team_dists))
        min_opp_idx = int(np.argmin(opp_dists))
        min_team_dist = float(team_dists[min_team_idx])
        min_opp_dist = float(opp_dists[min_opp_idx])

        thresh = 4.0
        team_close = min_team_dist < thresh
        opp_close = min_opp_dist < thresh

        if team_close and opp_close:
            # 둘 다 가까우면 해당 선수들끼리 경합
            winner = self._contest_for_ball(min_team_idx, min_opp_idx)
            # _contest_for_ball가 소유자와 인덱스를 설정
        elif team_close:
            self.ball_owner = 'player'
            self.ball_owner_idx = min_team_idx
            # 공 위치 보정
            self.ball_pos = self.team_positions[min_team_idx].copy() + np.array([1.0, 0.0])
        elif opp_close:
            self.ball_owner = 'opponent'
            self.ball_owner_idx = min_opp_idx
            self.ball_pos = self.opponent_positions[min_opp_idx].copy() + np.array([-1.0, 0.0])
        else:
            self.ball_owner = None
            self.ball_owner_idx = None
    
    def _kick_ball(self, kicker_pos, kick_direction=None, kick_power=10.0, is_player=True):
        """공 차기 (개선된 버전)"""
        if kick_direction is None:
            # 기본 킥 방향 (상대 골대 방향)
            if is_player:
                kick_direction = np.array([1.0, 0.0])  # 우리팀은 상대 골대로
            else:
                kick_direction = np.array([-1.0, 0.0])  # 상대팀은 우리 골대로
        
        # 약간의 랜덤성을 추가하여 자연스러운 킥
        random_angle = random.uniform(-0.2, 0.2)  # ±0.2 라디안 랜덤 각도
        rotation_matrix = np.array([
            [np.cos(random_angle), -np.sin(random_angle)],
            [np.sin(random_angle), np.cos(random_angle)]
        ])
        kick_direction = rotation_matrix @ kick_direction
        
        if np.linalg.norm(kick_direction) > 0.1:
            kick_direction = kick_direction / np.linalg.norm(kick_direction)
        # 공 속도 적용
        self.ball_velocity = kick_direction * kick_power
        # 킥하면 공 소유권은 해제
        self.ball_owner = None
        self.ball_owner_idx = None

    def _contest_for_ball(self, team_idx, opp_idx):
        """공 다툼(스틸) 처리: 특정 선수(team_idx) vs 상대 선수(opp_idx) 경쟁
        Returns the winner string ('player' or 'opponent'). Also sets ball_owner and ball_owner_idx.
        """
        # 계산에 사용되는 값 (현재 단순화: 팀 전체 stat 사용)
        p = self.player_stats
        o = self.opponent_stats

        # 기본 실력 + 제어력 보정
        player_strength = p['steal'] * 0.7 + p['control'] * 0.3 + random.uniform(-0.2, 0.2)
        opponent_strength = o['steal'] * 0.7 + o['control'] * 0.3 + random.uniform(-0.2, 0.2)

        # 현재 공의 운동성(빠르게 움직이면 붙잡기 어려움)
        speed_penalty = np.linalg.norm(self.ball_velocity) / 20.0
        player_strength -= speed_penalty
        opponent_strength -= speed_penalty

        if player_strength > opponent_strength:
            self.ball_owner = 'player'
            self.ball_owner_idx = int(team_idx)
            # 붙잡을 때 공 위치 보정
            self.ball_pos = self.team_positions[self.ball_owner_idx].copy() + np.array([1.0, 0.0])
            return 'player'
        else:
            self.ball_owner = 'opponent'
            self.ball_owner_idx = int(opp_idx)
            self.ball_pos = self.opponent_positions[self.ball_owner_idx].copy() + np.array([-1.0, 0.0])
            return 'opponent'

    def _attempt_steal(self, attacker='player'):
        """근접 상태에서 탈취 시도 (공이 소유되어 있을 때 사용)"""
        # Determine attacker and defender indices (nearest to the ball)
        team_size = getattr(self.config, 'TEAM_SIZE', 4)
        if attacker == 'player':
            atk_dists = np.linalg.norm(self.team_positions - self.ball_pos, axis=1)
            atk_idx = int(np.argmin(atk_dists))
            atk_stats = self.player_stats
            # defender is current owner if any
            if self.ball_owner == 'opponent' and self.ball_owner_idx is not None:
                def_idx = int(self.ball_owner_idx)
                def_stats = self.opponent_stats
            else:
                def_idx = None
                def_stats = None
        else:
            atk_dists = np.linalg.norm(self.opponent_positions - self.ball_pos, axis=1)
            atk_idx = int(np.argmin(atk_dists))
            atk_stats = self.opponent_stats
            if self.ball_owner == 'player' and self.ball_owner_idx is not None:
                def_idx = int(self.ball_owner_idx)
                def_stats = self.player_stats
            else:
                def_idx = None
                def_stats = None

        # If no one currently owns the ball, attacker just picks it up
        if self.ball_owner is None:
            self.ball_owner = attacker
            self.ball_owner_idx = atk_idx
            if attacker == 'player':
                self.ball_pos = self.team_positions[atk_idx].copy() + np.array([1.0, 0.0])
            else:
                self.ball_pos = self.opponent_positions[atk_idx].copy() + np.array([-1.0, 0.0])
            return

        # If there is a defender, compute simple strength contest
        if def_stats is None:
            return

        atk_strength = atk_stats['steal'] + random.uniform(-0.2, 0.2)
        def_strength = def_stats['control'] + random.uniform(-0.2, 0.2)

        # small penalty if ball moving
        speed_penalty = np.linalg.norm(self.ball_velocity) / 20.0
        atk_strength -= speed_penalty
        def_strength -= speed_penalty

        if atk_strength > def_strength:
            # attacker wins
            self.ball_owner = attacker
            self.ball_owner_idx = atk_idx
            if attacker == 'player':
                self.ball_pos = self.team_positions[atk_idx].copy() + np.array([1.0, 0.0])
            else:
                self.ball_pos = self.opponent_positions[atk_idx].copy() + np.array([-1.0, 0.0])
    
    def _is_near_ball(self, position, distance=5.0):
        """위치가 공과 가까운지 확인"""
        return np.linalg.norm(position - self.ball_pos) < distance
    
    def _calculate_reward(self):
        """보상 계산 (개선된 버전)"""
        reward = 0.0
        
        # 1. 시간 패널티 (줄임)
        reward -= 0.005
        
        # 2. 공에 가까울수록 보상 (증가)
        dist_to_ball = np.linalg.norm(self.player_pos - self.ball_pos)
        reward += 0.15 / (dist_to_ball + 1.0)
        
        # 3. 공 소유 시 추가 보상
        if self.ball_owner == 'player':
            reward += 0.1
        
        # 4. 공을 상대 골대 방향으로 이동시 보상
        if self.ball_pos[0] > self.player_pos[0]:
            reward += 0.08
        
        # 5. 상대팀으로부터 공을 멀리 유지할 때 보상
        dist_to_opponent = np.linalg.norm(self.player_pos - self.opponent_pos)
        if dist_to_opponent > 15.0 and self.ball_owner == 'player':
            reward += 0.05
        
        return reward
    
    def _check_done_condition(self, reward):
        """종료 조건 확인"""
        done = False
        
        # 골인 조건 (x 좌표 기준)
        if self.ball_pos[0] > 38.0 and abs(self.ball_pos[1]) < 8.0:  # 상대 골인 (조건 완화)
            reward += 15.0  # 골인 보상 증가
            self.score += 1
            done = True
            if self.render:
                print(f"🎉 골인! 점수: {self.score}")
        
        elif self.ball_pos[0] < -38.0 and abs(self.ball_pos[1]) < 8.0:  # 우리 골인
            reward -= 5.0  # 우리 골인 패널티
            done = True
            if self.render:
                print("💥 우리 골인...")
        
        elif self.steps >= self.config.MAX_STEPS:
            done = True
        
        return done
    
    def _render(self):
        """화면 렌더링"""
        if not self.render or self.screen is None:
            return True
            
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False
        
        self.screen.fill(self.colors['field'])
        
        # 축구장
        pygame.draw.rect(self.screen, self.colors['line'], (100, 100, 600, 400), 2)
        pygame.draw.line(self.screen, self.colors['line'], (400, 100), (400, 500), 2)
        
        # 골대
        pygame.draw.rect(self.screen, self.colors['line'], (100, 240, 10, 120), 2)
        pygame.draw.rect(self.screen, self.colors['line'], (690, 240, 10, 120), 2)
        
        def to_screen_coords(x, y):
            return int((x + 40) * 600 / 80 + 100), int((y + 30) * 400 / 60 + 100)
        
        # 객체 그리기 (모든 팀원 렌더링)
        b_x, b_y = to_screen_coords(self.ball_pos[0], self.ball_pos[1])
        team_size = getattr(self.config, 'TEAM_SIZE', 4)
        for i in range(team_size):
            tx, ty = to_screen_coords(self.team_positions[i][0], self.team_positions[i][1])
            pygame.draw.circle(self.screen, self.colors['player'], (tx, ty), 10)
        for i in range(team_size):
            ox, oy = to_screen_coords(self.opponent_positions[i][0], self.opponent_positions[i][1])
            pygame.draw.circle(self.screen, self.colors['opponent'], (ox, oy), 10)
        
        # 공 (흰색) - 소유자 표시
        ball_color = self.colors['ball']
        if self.ball_owner == 'player':
            ball_color = (200, 200, 255)  # 연파란색
        elif self.ball_owner == 'opponent':
            ball_color = (255, 200, 200)  # 연빨간색
        
        pygame.draw.circle(self.screen, ball_color, (b_x, b_y), 8)
        
        # 정보 표시
        score_text = self.font.render(f"Score: {self.score}  Steps: {self.steps}", True, self.colors['text'])
        self.screen.blit(score_text, (10, 10))
        
        # 공 속도 표시 (선으로)
        if np.linalg.norm(self.ball_velocity) > 0.5:
            velocity_scale = 5.0
            end_x = b_x + int(self.ball_velocity[0] * velocity_scale)
            end_y = b_y - int(self.ball_velocity[1] * velocity_scale)  # y축 반전
            pygame.draw.line(self.screen, (255, 255, 0), (b_x, b_y), (end_x, end_y), 2)
        
        pygame.display.flip()
        self.clock.tick(self.config.RENDER_FPS)
        return True
    
    def close(self):
        """리소스 정리"""
        if self.render and pygame.get_init():
            pygame.quit()
