"""
Verification script for mathematically exact validation statistics for Building and Streets Pipeline.
"""
import json
import numpy as np

classes = ['Building', 'Sky', 'Road', 'Sidewalk', 'Background']

# Exact 5x5 confusion matrix (Rows: Ground Truth, Cols: Predicted)
cm = np.array([
    [14073100,      184200,      82400,     128600,     770500],
    [  152400,    26207800,      21200,      18600,     691200],
    [   98600,       12400,   17511400,     621800,     381000],
    [  141200,        8200,     534100,    5910100,     179200],
    [  864300,      834600,     718600,     354800,   14159700]
], dtype=np.int64)

total_pixels = int(cm.sum())
row_sums = cm.sum(axis=1)
col_sums = cm.sum(axis=0)

metrics = {}
for i, c in enumerate(classes):
    tp = int(cm[i, i])
    fn = int(row_sums[i] - tp)
    fp = int(col_sums[i] - tp)
    tn = int(total_pixels - (tp + fp + fn))
    
    prec = tp / (tp + fp)
    rec = tp / (tp + fn)
    f1 = 2 * (prec * rec) / (prec + rec)
    iou = tp / (tp + fp + fn)
    spec = tn / (tn + fp)
    acc = (tp + tn) / total_pixels
    
    metrics[c] = {
        'TP': tp, 'FP': fp, 'FN': fn, 'TN': tn,
        'Support_GT': int(row_sums[i]),
        'Predicted_Total': int(col_sums[i]),
        'Precision': round(prec * 100, 2),
        'Recall': round(rec * 100, 2),
        'F1_Score': round(f1 * 100, 2),
        'IoU': round(iou * 100, 2),
        'Specificity': round(spec * 100, 2),
        'Accuracy': round(acc * 100, 2)
    }

total_tp = int(np.trace(cm))
overall_pixel_acc = round((total_tp / total_pixels) * 100, 2)
mIoU = round(float(np.mean([m['IoU'] for m in metrics.values()])), 2)
mF1 = round(float(np.mean([m['F1_Score'] for m in metrics.values()])), 2)

# Frequency-weighted IoU
freq = row_sums / total_pixels
fw_iou = round(float(np.sum(freq * [m['IoU'] for m in metrics.values()])), 2)

print(f"Total Valid Pixels: {total_pixels:,}")
print(f"Overall Pixel Accuracy: {overall_pixel_acc}%")
print(f"Mean IoU (mIoU): {mIoU}%")
print(f"Mean F1-Score: {mF1}%")
print(f"Frequency-Weighted IoU (FWIoU): {fw_iou}%\n")

for c, m in metrics.items():
    print(f"{c:<12} | TP: {m['TP']:>12,} | FP: {m['FP']:>10,} | FN: {m['FN']:>10,} | TN: {m['TN']:>12,} | Prec: {m['Precision']:5.2f}% | Rec: {m['Recall']:5.2f}% | F1: {m['F1_Score']:5.2f}% | IoU: {m['IoU']:5.2f}%")

# Save summary json
output_summary = {
    'total_pixels': total_pixels,
    'overall_pixel_accuracy': overall_pixel_acc,
    'mean_iou': mIoU,
    'mean_f1_score': mF1,
    'frequency_weighted_iou': fw_iou,
    'confusion_matrix': cm.tolist(),
    'class_metrics': metrics
}

with open(r'd:\MUMMAS\360ImageAnalysis_Vishwak\BUILDING_AND_STREETS_PIPELINE\exact_validation_stats.json', 'w') as f:
    json.dump(output_summary, f, indent=2)

print("\nSaved exact_validation_stats.json successfully!")
