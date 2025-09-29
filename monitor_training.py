import os
import json
import glob
from datetime import datetime

def monitor_training():
    """Monitor the training progress and show latest results."""
    
    print("=== Training Monitor ===")
    print(f"Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()
    
    # Check for model directories
    model_dirs = [
        "t5-small-finetuned-en-to-kn-improved",
        "t5-small-finetuned-en-to-kn-small", 
        "t5-small-finetuned-en-to-kn"
    ]
    
    for model_dir in model_dirs:
        if os.path.exists(model_dir):
            print(f"📁 Found model directory: {model_dir}")
            
            # Check for checkpoints
            checkpoints = []
            for item in os.listdir(model_dir):
                if item.startswith("checkpoint-"):
                    try:
                        step_num = int(item.split("-")[1])
                        checkpoint_path = os.path.join(model_dir, item)
                        checkpoints.append((step_num, checkpoint_path))
                    except:
                        continue
            
            if checkpoints:
                checkpoints.sort(key=lambda x: x[0])
                print(f"   📋 Found {len(checkpoints)} checkpoints:")
                for step, path in checkpoints[-5:]:  # Show last 5
                    print(f"      - Step {step}: {path}")
                
                # Check the latest checkpoint for training logs
                latest_step, latest_path = max(checkpoints, key=lambda x: x[0])
                
                # Look for trainer state
                trainer_state_file = os.path.join(latest_path, "trainer_state.json")
                if os.path.exists(trainer_state_file):
                    with open(trainer_state_file, 'r') as f:
                        trainer_state = json.load(f)
                    
                    print(f"   📊 Latest training stats (Step {latest_step}):")
                    log_history = trainer_state.get('log_history', [])
                    if log_history:
                        latest_log = log_history[-1]
                        if 'eval_bleu' in latest_log:
                            print(f"      BLEU Score: {latest_log['eval_bleu']:.4f}")
                        if 'train_loss' in latest_log:
                            print(f"      Training Loss: {latest_log['train_loss']:.4f}")
                        if 'eval_loss' in latest_log:
                            print(f"      Validation Loss: {latest_log['eval_loss']:.4f}")
            else:
                print(f"   ⏳ No checkpoints found yet (training in progress)")
            print()
    
    # Check for log files
    log_files = glob.glob("*.log")
    if log_files:
        print("📋 Log files found:")
        for log_file in log_files:
            print(f"   - {log_file}")
        print()
    
    print("💡 To test translation after training completes, run:")
    print("   python translate_improved.py 'Hello, how are you?'")
    print()
    print("🔄 Run this monitor script again with: python monitor_training.py")

if __name__ == "__main__":
    monitor_training()
