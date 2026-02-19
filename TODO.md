# Task: Show classification output as percentages

## Steps:
- [ ] Modify src/predict_live.py to:
  - [ ] Import joblib and ENCODER_PATH from config
  - [ ] Load the encoder to get class labels
  - [ ] Convert probabilities to percentages
  - [ ] Map class labels: stubble → "stubble burning", road_dust → "road dust"
  - [ ] Format output nicely
