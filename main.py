import tensorflow as tf
import numpy as np
import os
import time
from config import Config
from environment.soccer_env import SoccerEnvironment
from agents.dqn_agent import DQNAgent
from utils.gpu_utils import setup_gpu

class SoccerTrainer:
    """AI 축구 학습 메인 클래스"""
    
    def __init__(self):
        self.config = Config()
        self.env = None
        self.agent = None
        self.start_time = None
        
    def setup(self):
        """학습 환경 설정"""
        print("🚀 AI 축구 학습 시스템 초기화 중...")
        
        setup_gpu()
        
        # 환경 생성
        self.env = SoccerEnvironment(render=True)
        
        # 에이전트 생성 (컴파일 포함)
        self.agent = DQNAgent(self.config.STATE_DIM, self.config.ACTION_DIM)
        
        os.makedirs('trained_models', exist_ok=True)
        
        print("✅ 시스템 초기화 완료")
        print(f"🎯 학습 파라미터:")
        print(f"   - 배치 크기: {self.config.BATCH_SIZE}")
        print(f"   - 메모리 크기: {self.config.MEMORY_SIZE}")
        print(f"   - 학습률: {self.config.LEARNING_RATE}")
        
    def train(self, total_episodes=100):
        """학습 실행"""
        print(f"\n🎮 학습 시작 (총 {total_episodes} 에피소드)")
        self.start_time = time.time()
        
        episode_rewards = []
        
        try:
            for episode in range(total_episodes):
                state = self.env.reset()
                total_reward = 0
                steps = 0
                
                for step in range(self.config.MAX_STEPS):
                    action = self.agent.act(state)
                    next_state, reward, done, _ = self.env.step(action)
                    
                    self.agent.remember(state, action, reward, next_state, done)
                    
                    # 충분한 메모리가 쌓이면 학습
                    if len(self.agent.memory) > self.config.BATCH_SIZE:
                        self.agent.replay()
                    
                    state = next_state
                    total_reward += reward
                    steps += 1
                    
                    if done:
                        break
                
                episode_rewards.append(total_reward)
                
                # 진행 상황 출력 (매 에피소드 출력)
                elapsed = time.time() - self.start_time
                eps_per_sec = (episode + 1) / elapsed if elapsed > 0 else 0
                
                print(f"📈 에피소드 {episode:3d}/{total_episodes}: "
                      f"보상={total_reward:6.2f}, 스텝={steps:3d}, "
                      f"ε={self.agent.epsilon:.3f}, 속도={eps_per_sec:.2f} eps/sec")
                
                # 일정 주기로 모델 저장
                if episode % 20 == 0 and episode > 0:
                    self._save_checkpoint(episode, total_reward)
            
            # 최종 모델 저장
            self._save_final_model()
            
        except Exception as e:
            print(f"\n❌ 에러 발생: {e}")
            if episode_rewards:
                self._save_checkpoint("error", episode_rewards[-1])
        
        finally:
            if hasattr(self.env, 'close'):
                self.env.close()
            self._print_final_stats(episode_rewards)
    
    def _save_checkpoint(self, episode, reward):
        """체크포인트 저장"""
        filename = f"trained_models/checkpoint_ep{episode}_reward{reward:.1f}.h5"
        self.agent.save_model(filename)
    
    def _save_final_model(self):
        """최종 모델 저장"""
        self.agent.save_model("trained_models/final_soccer_model.h5")
        print("💾 최종 모델 저장 완료!")
    
    def _print_final_stats(self, rewards):
        """최종 통계 출력"""
        if not rewards:
            print("📊 학습 데이터 없음")
            return
            
        total_time = time.time() - self.start_time
        avg_reward = np.mean(rewards)
        max_reward = np.max(rewards)
        
        print(f"\n🎉 학습 완료!")
        print(f"⏱️  총 소요 시간: {total_time:.2f}초")
        print(f"📊 평균 보상: {avg_reward:.2f}")
        print(f"🏆 최고 보상: {max_reward:.2f}")
        print(f"📈 총 에피소드: {len(rewards)}")

def main():
    """메인 함수"""
    print("=" * 50)
    print("       AI 축구 강화학습 프로젝트")
    print("       모델 컴파일 버그 수정 버전")
    print("=" * 50)
    
    trainer = SoccerTrainer()
    trainer.setup()
    trainer.train(total_episodes=100)
    
    print("\n🎯 프로그램 종료")

if __name__ == "__main__":
    main()
