# nnU-Net Training and Prediction Pipeline
# Reproducible commands for Dataset701_DRG2D (2D axon/myelin segmentation)

# ========================================
# Environment Setup (adjust paths as needed)
# ========================================
$DATASET_ID = 701
$DATASET_NAME = "Dataset701_DRG2D"
$CONFIG = "2d"
$FOLD = 0

# Set environment variables for nnU-Net paths
$env:nnUNet_raw = "C:\Users\Youssef\Documents\Cours\ADS\nnUNet_raw"
$env:nnUNet_preprocessed = "C:\Users\Youssef\Documents\Cours\ADS\nnUNet_preprocessed"
$env:nnUNet_results = "C:\Users\Youssef\Documents\Cours\ADS\nnUNet_results"

# ========================================
# Step 1: Prepare Dataset (PNG → NIfTI)
# ========================================
Write-Host "`n=== Step 1: Data Preparation ===" -ForegroundColor Cyan
python prepare_dataset.py
if ($LASTEXITCODE -ne 0) { throw "Data preparation failed" }

# ========================================
# Step 2: Verify Dataset Integrity
# ========================================
Write-Host "`n=== Step 2: Dataset Verification ===" -ForegroundColor Cyan
& "C:/Users/Youssef/Documents/Cours/ADS/.venv/Scripts/nnUNetv2_plan_and_preprocess.exe" `
    -d $DATASET_ID `
    --verify_dataset_integrity
if ($LASTEXITCODE -ne 0) { throw "Dataset verification failed" }

# ========================================
# Step 3: Plan and Preprocess Dataset
# ========================================
Write-Host "`n=== Step 3: Planning and Preprocessing ===" -ForegroundColor Cyan
& "C:/Users/Youssef/Documents/Cours/ADS/.venv/Scripts/nnUNetv2_plan_and_preprocess.exe" `
    -d $DATASET_ID `
    -c $CONFIG `
    --verbose
if ($LASTEXITCODE -ne 0) { throw "Planning/preprocessing failed" }

# ========================================
# Step 4: Train Model
# ========================================
Write-Host "`n=== Step 4: Training (Fold $FOLD) ===" -ForegroundColor Cyan
# Training runs for default 1000 epochs (nnU-Net decides automatically)
# Use --npz flag to save softmax predictions during training
& "C:/Users/Youssef/Documents/Cours/ADS/.venv/Scripts/nnUNetv2_train.exe" `
    $DATASET_ID `
    $CONFIG `
    $FOLD `
    --npz
if ($LASTEXITCODE -ne 0) { throw "Training failed" }

# Note: To train all 5 folds (for cross-validation), run:
# for ($f = 0; $f -lt 5; $f++) {
#     & "nnUNetv2_train.exe" $DATASET_ID $CONFIG $f --npz
# }

# ========================================
# Step 5: Predict on Test Set
# ========================================
Write-Host "`n=== Step 5: Prediction on Test Set ===" -ForegroundColor Cyan
$PREDS_DIR = "C:\Users\Youssef\Documents\Cours\ADS\preds_701_2d_fold$FOLD"
$IMAGES_TS = "$env:nnUNet_raw\$DATASET_NAME\imagesTs"

& "C:/Users/Youssef/Documents/Cours/ADS/.venv/Scripts/nnUNetv2_predict.exe" `
    -d $DATASET_ID `
    -i $IMAGES_TS `
    -o $PREDS_DIR `
    -c $CONFIG `
    -f $FOLD
if ($LASTEXITCODE -ne 0) { throw "Prediction failed" }

Write-Host "`n=== Predictions saved to: $PREDS_DIR ===" -ForegroundColor Green

# ========================================
# Step 6: Predict on Training Set (for evaluation)
# ========================================
Write-Host "`n=== Step 6: Prediction on Training Set ===" -ForegroundColor Cyan
$PREDS_TRAIN_DIR = "C:\Users\Youssef\Documents\Cours\ADS\preds_701_2d_train_fold$FOLD"
$IMAGES_TR = "$env:nnUNet_raw\$DATASET_NAME\imagesTr"

& "C:/Users/Youssef/Documents/Cours/ADS/.venv/Scripts/nnUNetv2_predict.exe" `
    -d $DATASET_ID `
    -i $IMAGES_TR `
    -o $PREDS_TRAIN_DIR `
    -c $CONFIG `
    -f $FOLD
if ($LASTEXITCODE -ne 0) { throw "Training set prediction failed" }

Write-Host "`n=== Training predictions saved to: $PREDS_TRAIN_DIR ===" -ForegroundColor Green

# ========================================
# Step 7: Evaluate with MONAI Dice
# ========================================
Write-Host "`n=== Step 7: Dice Score Evaluation ===" -ForegroundColor Cyan

# Evaluate on training set
Write-Host "`nEvaluating Training Set..." -ForegroundColor Yellow
python eval_dice.py $PREDS_TRAIN_DIR "$env:nnUNet_raw\$DATASET_NAME\labelsTr" --mode 3c

# Evaluate on test/validation set
Write-Host "`nEvaluating Test Set..." -ForegroundColor Yellow
python eval_dice.py $PREDS_DIR "$env:nnUNet_raw\$DATASET_NAME\labelsTs" --mode 3c

Write-Host "`n=== Pipeline Complete! ===" -ForegroundColor Green

# ========================================
# Additional Useful Commands
# ========================================
<#
# Find best configuration (if you tried multiple):
nnUNetv2_find_best_configuration $DATASET_ID -c 2d 3d_fullres

# Ensemble predictions from multiple folds:
nnUNetv2_ensemble -i folder_fold0 folder_fold1 folder_fold2 -o ensemble_output

# Export model for sharing:
nnUNetv2_export_model_to_zip -d $DATASET_ID -c $CONFIG -f $FOLD -o model_fold0.zip
#>
