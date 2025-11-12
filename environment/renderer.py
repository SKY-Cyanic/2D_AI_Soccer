import pygame
import numpy as np
from config import Config

class AdvancedRenderer:
    """고급 렌더링 클래스 (향후 확장용)"""
    
    def __init__(self):
        self.config = Config()
        self.screen = None
        self.initialized = False
        
    def init(self):
        """렌더러 초기화"""
        try:
            pygame.init()
            self.screen = pygame.display.set_mode(
                (self.config.SCREEN_WIDTH, self.config.SCREEN_HEIGHT)
            )
            self.initialized = True
        except Exception as e:
            print(f"⚠️ 렌더러 초기화 실패: {e}")
            
    def close(self):
        """렌더러 종료"""
        if self.initialized:
            pygame.quit()
