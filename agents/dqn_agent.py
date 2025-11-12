import tensorflow as tf
import numpy as np
from config import Config

class DQNAgent:
    """DQN 에이전트"""
    
    def __init__(self, state_size, action_size):
        self.config = Config()
        self.state_size = state_size
        self.action_size = action_size
        
        # 신경망 생성 및 컴파일
        self.model = self._build_model()
        self.model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=self.config.LEARNING_RATE),
            loss='mse'
        )  # 컴파일 추가!
        
        self.epsilon = self.config.EPSILON_START
        self.memory = []
        
        print(f"🧠 DQN 에이전트 생성 완료")
        print(f"   - 상태 차원: {state_size}, 행동 차원: {action_size}")
        print(f"   - 신경망 파라미터: {self.model.count_params():,}")
    
    def _build_model(self):
        """신경망 구성"""
        model = tf.keras.Sequential()
        
        model.add(tf.keras.layers.Dense(
            self.config.HIDDEN_LAYERS[0],
            activation='relu',
            input_shape=(self.state_size,)
        ))
        
        for units in self.config.HIDDEN_LAYERS[1:]:
            model.add(tf.keras.layers.Dense(units, activation='relu'))
        
        model.add(tf.keras.layers.Dense(self.action_size, activation='linear'))
        
        return model
    
    def act(self, state):
        """행동 선택"""
        if np.random.random() <= self.epsilon:
            return np.random.randint(self.action_size)
        
        state_batch = tf.convert_to_tensor([state], dtype=tf.float32)
        q_values = self.model(state_batch, training=False)
        return tf.argmax(q_values[0]).numpy()
    
    def remember(self, state, action, reward, next_state, done):
        """경험 저장"""
        if len(self.memory) > self.config.MEMORY_SIZE:
            self.memory.pop(0)
        self.memory.append((state, action, reward, next_state, done))
    
    def replay(self):
        """경험 재생으로 학습"""
        if len(self.memory) < self.config.BATCH_SIZE:
            return
        
        batch_indices = np.random.choice(len(self.memory), self.config.BATCH_SIZE, replace=False)
        batch = [self.memory[i] for i in batch_indices]
        
        states = np.array([exp[0] for exp in batch], dtype=np.float32)
        actions = np.array([exp[1] for exp in batch], dtype=np.int32)
        rewards = np.array([exp[2] for exp in batch], dtype=np.float32)
        next_states = np.array([exp[3] for exp in batch], dtype=np.float32)
        dones = np.array([exp[4] for exp in batch], dtype=np.bool_)
        
        # 타겟 Q값 계산
        next_q_values = self.model.predict(next_states, verbose=0)
        target_q = self.model.predict(states, verbose=0)
        
        for i in range(self.config.BATCH_SIZE):
            if dones[i]:
                target_q[i][actions[i]] = rewards[i]
            else:
                target_q[i][actions[i]] = rewards[i] + self.config.GAMMA * np.max(next_q_values[i])
        
        # 모델 학습 (컴파일 후 가능)
        self.model.fit(states, target_q, epochs=1, verbose=0, batch_size=self.config.BATCH_SIZE)
        
        if self.epsilon > self.config.EPSILON_MIN:
            self.epsilon *= self.config.EPSILON_DECAY
    
    def save_model(self, filepath):
        """모델 저장"""
        self.model.save(filepath)
        print(f"💾 모델 저장: {filepath}")
