class Config:
    GPU_MEMORY_LIMIT = 6144
    USE_GPU = True
    
    FIELD_WIDTH = 80
    FIELD_HEIGHT = 60
    TEAM_SIZE = 4
    MAX_STEPS = 300  # 증가
    # 상태 차원: 각 팀의 플레이어 위치(TEAM_SIZE * 2) * 2팀 + 공 위치(2)
    STATE_DIM = TEAM_SIZE * 4 + 2
    # 행동 차원: 위,아래,좌,우,슛,패스,태클,대기
    ACTION_DIM = 8
    
    BATCH_SIZE = 32
    MEMORY_SIZE = 3000  # 증가
    LEARNING_RATE = 0.001
    GAMMA = 0.95
    EPSILON_START = 1.0
    EPSILON_MIN = 0.01
    EPSILON_DECAY = 0.998  # 더 느리게 감소
    
    HIDDEN_LAYERS = [64, 32]
    
    RENDER_FPS = 30
    SCREEN_WIDTH = 800
    SCREEN_HEIGHT = 600
    # 동작 모드: 학습 중에는 DQN 제어, 시연/디버깅 시에는 스크립트 플레이어 사용
    # True로 설정하면 파란(우리) 에이전트가 내부 스크립트로 동작하여 즉시 공격/드리블 행동을 수행합니다.
    SCRIPTED_PLAYER = True

    # 튜닝 가능한 플레이어 파라미터(스크립트 모드에서 사용)
    PLAYER_DRIBBLE_SPEED = 1.6
    PLAYER_LATERAL_FACTOR = 0.3
    PLAYER_MAX_MOVE = 2.2
    PLAYER_SHOT_CLOSE_CHANCE = 0.35
    PLAYER_SHOT_FAR_CHANCE = 0.12
