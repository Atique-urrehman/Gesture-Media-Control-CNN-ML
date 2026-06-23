import sys
import os

# Append internal source scope to system path execution trees
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

import train_model
import gesture_controller

def main():
    print("=========================================")
    print("   ML Hand Gesture Controller Interface  ")
    print("=========================================")
    print("1. Run Pipeline Model Training Execution Routine")
    print("2. Run Live Media Playback Tracking Engine")
    print("3. Terminate Environment Execution")
    print("=========================================")
    
    choice = input("Select Operation Index [1-3]: ")
    
    if choice == '1':
        train_model.train()
    elif choice == '2':
        if not os.path.exists('models/best_model.keras'):
            print("[ERROR] Trained model artifact weights could not be found. Execute step (1) first.")
            return
        gesture_controller.run_inference_engine()
    elif choice == '3':
        print("Closing application...")
        sys.exit(0)
    else:
        print("Invalid operational index flag provided.")

if __name__ == '__main__':
    main()