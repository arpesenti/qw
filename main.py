from engine import QwEngine

def main():
    print("Testing QwEngine Phase 1: Model Loading")
    model_dir = "/home/armando/Models/unsloth/Qwen3.6-27B-NVFP4"
    
    engine = QwEngine(model_dir=model_dir)
    engine.load()

if __name__ == "__main__":
    main()
