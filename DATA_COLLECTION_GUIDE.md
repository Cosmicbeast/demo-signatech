# 📸 Data Collection & Model Retraining Guide

## 🎯 Problem
Your current Keras model is biased (only detects "please" and "where") because of poor training data.

## ✅ Solution
Collect new balanced training data and retrain the model properly.

---

## 📊 Step 1: Collect Training Data

### Run the Data Collection Tool:
```bash
python collect_keras_data.py
```

### How to Use:

1. **Select a gesture class** (Press 1-7):
   - 1 = wait
   - 2 = where
   - 3 = i need help
   - 4 = stop
   - 5 = hungry
   - 6 = please
   - 7 = sick

2. **Perform the gesture** in front of the camera

3. **Capture images**:
   - Press **SPACE** to capture one image
   - Press **D** to enable auto-capture (captures every 0.5 seconds)

4. **Repeat for all classes**

### 📏 Recommended Data:
- **Minimum**: 100 images per class
- **Recommended**: 150-200 images per class
- **Total**: 700-1400 images for all 7 classes

### 💡 Tips for Good Data:
- ✅ Vary your hand position (left, center, right)
- ✅ Vary distance from camera (close, medium, far)
- ✅ Vary lighting conditions
- ✅ Vary background
- ✅ Make gestures clear and distinct
- ✅ Hold each gesture steady for 2-3 seconds
- ❌ Don't blur images (move slowly)
- ❌ Don't use similar gestures for different classes

### Controls:
- **1-7**: Select gesture class
- **SPACE**: Capture single image
- **D**: Toggle auto-capture mode
- **C**: Clear current class data
- **Q**: Quit and save

### Output:
Images saved in: `training_data/`
```
training_data/
├── wait/
│   ├── wait_20260404_120530_001.jpg
│   ├── wait_20260404_120531_002.jpg
│   └── ...
├── where/
├── i_need_help/
├── stop/
├── hungry/
├── please/
├── sick/
└── metadata.json
```

---

## 🎓 Step 2: Train Model on Teachable Machine

### 1. Go to Teachable Machine:
```
https://teachablemachine.withgoogle.com
```

### 2. Create New Project:
- Click "Get Started"
- Choose "Image Project"
- Select "Standard image model"

### 3. Upload Your Data:

For each class:
1. Click "Add a class" or rename existing classes
2. Name it exactly: `wait`, `where`, `i_need_help`, etc.
3. Click "Upload" → "Choose images from your files"
4. Select all images from that class folder
5. Repeat for all 7 classes

### 4. Train the Model:
- Click "Train Model"
- **Advanced settings** (recommended):
  - Epochs: 50-100 (more = better, but slower)
  - Batch size: 16
  - Learning rate: 0.001
- Wait for training to complete (5-15 minutes)

### 5. Test the Model:
- Use the "Preview" section
- Test with your webcam
- Make sure all 7 gestures are recognized correctly
- If not, collect more data for problematic classes

### 6. Export the Model:
- Click "Export Model"
- Select "TensorFlow" tab
- Choose "Keras" format
- Click "Download my model"
- You'll get a zip file with:
  - `keras_model.h5`
  - `labels.txt`

---

## 🔄 Step 3: Replace Old Model

### 1. Extract the downloaded zip file

### 2. Replace files:
```bash
# Backup old model (optional)
move gesture_model\keras_Model.h5 gesture_model\keras_Model.h5.backup
move gesture_model\labels.txt gesture_model\labels.txt.backup

# Copy new model
copy keras_model.h5 gesture_model\keras_Model.h5
copy labels.txt gesture_model\labels.txt
```

### 3. Update labels.txt format:
The file should look like:
```
0 wait
1 where
2 i need help
3 stop
4 hungry
5 please
6 sick
```

---

## 🚀 Step 4: Test New Model

### Run the Keras demo:
```bash
python run_keras.py
```

### What to check:
- ✅ All 7 gestures are detected
- ✅ Confidence is high (>80%) for correct gestures
- ✅ No bias toward one gesture
- ✅ Smooth transitions between gestures

### If still biased:
1. Check if you have balanced data (similar count for each class)
2. Collect more data for underrepresented classes
3. Retrain with more epochs (100+)
4. Make sure gestures are visually distinct

---

## 📈 Step 5: Verify with Diagnostic Tool

### Run diagnostic:
```bash
python diagnose_keras.py
```

### What to look for:
- All 7 classes should show up in predictions
- No single class should dominate (>50% all the time)
- Confidence should be distributed across classes based on your gesture

---

## 🎯 Quick Reference

### Collect Data:
```bash
python collect_keras_data.py
```
**Goal**: 150-200 images per class

### Train Model:
1. Upload to Teachable Machine
2. Train with 50-100 epochs
3. Download Keras model

### Replace Model:
```bash
copy keras_model.h5 gesture_model\keras_Model.h5
copy labels.txt gesture_model\labels.txt
```

### Test Model:
```bash
python run_keras.py
```

---

## 💡 Pro Tips

### For Best Results:
1. **Balanced data**: Equal images for each class
2. **Quality over quantity**: 150 good images > 500 bad images
3. **Variety**: Different angles, lighting, backgrounds
4. **Consistency**: Same gesture should look similar across images
5. **Distinction**: Different gestures should look clearly different

### Common Issues:

**Model still biased?**
- Collect 50+ more images for underrepresented classes
- Retrain with more epochs

**Low confidence?**
- Gestures too similar - make them more distinct
- Images too blurry - capture clearer images
- Inconsistent gestures - be more consistent

**Wrong predictions?**
- Gestures overlap - choose more distinct gestures
- Need more training data
- Increase epochs to 100+

---

## 📊 Data Collection Checklist

- [ ] Collected 150+ images for "wait"
- [ ] Collected 150+ images for "where"
- [ ] Collected 150+ images for "i need help"
- [ ] Collected 150+ images for "stop"
- [ ] Collected 150+ images for "hungry"
- [ ] Collected 150+ images for "please"
- [ ] Collected 150+ images for "sick"
- [ ] Varied hand positions
- [ ] Varied lighting
- [ ] Varied backgrounds
- [ ] Clear, non-blurry images
- [ ] Distinct gestures

---

## 🎉 Success Criteria

Your model is ready when:
- ✅ All 7 gestures detected correctly
- ✅ Confidence >75% for correct gestures
- ✅ No single gesture dominates
- ✅ Smooth, stable predictions
- ✅ Works in different lighting conditions

---

**Now go collect that data and train a proper model!** 🚀
