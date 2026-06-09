# OB retest vision dataset

This folder is isolated from the legacy LLM flow. It generates a computer
vision dataset for Order Block retests, especially wick retests, without
drawing future candles after the decision candle.

## Quick start

Generate a small inspection dataset:

```powershell
python vision_ob_retest/generate_ob_retest_dataset.py --max-samples 300
```

Generate a preview sheet:

```powershell
python vision_ob_retest/preview_ob_retest_samples.py
```

Run preliminary checks:

```powershell
python -m unittest discover -s vision_ob_retest/tests
```

## Output

Default output:

```text
vision_ob_retest/runtime/ob_retest_dataset/
  images/
  labels.csv
  manifest.json
  preview_samples.png
```

`labels.csv` is chronological and contains a `split` column (`train`, `val`,
`test`) produced without random shuffling.

## Labels

- `bullish_wick_retest`
- `bearish_wick_retest`
- `body_retest_or_deep_touch`
- `invalidated`
- `no_retest`

## TensorFlow cloud training

A TensorFlow/Keras training script is included for AMD cloud runs:

```powershell
python vision_ob_retest/train_ob_retest_cnn_tf.py `
  --dataset-dir vision_ob_retest/runtime/ob_retest_dataset `
  --output-dir vision_ob_retest/runtime/ob_retest_model
```

The local priority is dataset generation and validation. The training script is
provided so the generated data can be consumed directly on the cloud.

