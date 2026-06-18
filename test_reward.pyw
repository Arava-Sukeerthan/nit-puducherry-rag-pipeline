import sys
import os

# Add the 'src' directory to Python's path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# Now the import will work because 'src' is in the path, 
# making 'optimization' a valid sub-package
from optimization.reward_model import evaluate_response

score = evaluate_response(
    "What is oral cancer?",
    "Oral cancer is a malignant disease affecting the oral cavity."
)

print(score)