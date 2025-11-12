import tensorflow as tf
import os
from config import Config

def setup_gpu():
    """GPU 설정 함수"""
    config = Config()
    
    if not config.USE_GPU:
        os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
        print("🔶 CPU 모드로 실행")
        return
    
    gpus = tf.config.experimental.list_physical_devices('GPU')
    
    if gpus:
        try:
            # GPU 메모리 설정
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
            
            # 메모리 제한 설정
            tf.config.experimental.set_virtual_device_configuration(
                gpus[0],
                [tf.config.experimental.VirtualDeviceConfiguration(
                    memory_limit=config.GPU_MEMORY_LIMIT
                )]
            )
            
            print(f"✅ GPU 설정 완료")
            print(f"   - 사용 GPU: {gpus[0].name}")
            print(f"   - 메모리 제한: {config.GPU_MEMORY_LIMIT / 1024:.1f} GB")
            
        except RuntimeError as e:
            print(f"⚠️ GPU 설정 오류: {e}")
            print("🔶 CPU 모드로 전환")
            os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    else:
        print("❌ GPU를 찾을 수 없음")
        print("🔶 CPU 모드로 실행")
        os.environ['CUDA_VISIBLE_DEVICES'] = '-1'

def check_gpu_status():
    """GPU 상태 확인"""
    gpus = tf.config.experimental.list_physical_devices('GPU')
    
    if gpus:
        print("🎯 GPU 상태:")
        for i, gpu in enumerate(gpus):
            print(f"   GPU {i}: {gpu.name}")
        
        # 메모리 정보
        from tensorflow.python.client import device_lib
        devices = device_lib.list_local_devices()
        
        for device in devices:
            if device.device_type == 'GPU':
                memory_info = device.memory_limit / (1024**3)  # GB 변환
                print(f"   - 메모리: {memory_info:.1f} GB")
    else:
        print("❌ 사용 가능한 GPU 없음")
