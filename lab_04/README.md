# Lab 04 — Track handwritten digit experiments with MLflow

## What is MLflow?

**MLflow is a tool for keeping a record of your machine learning experiments.** Imagine training two models and trying to remember which settings produced each score. MLflow saves those details and shows the runs together in a browser.

| Term | What it means in this lab |
| --- | --- |
| Experiment | The folder in MLflow that groups our handwritten digit runs |
| Run | One training attempt, such as `depth-3` |
| Parameter | A setting we choose before training, such as `max_depth=3` |
| Metric | A score we measure after training, such as test accuracy |
| Artifact | An output file MLflow saves, such as the confusion matrix |

Scikit-learn trains the decision trees. MLflow records the settings and scores, saves the fitted models, and lets you compare the runs. [MLflow Tracking docs](https://mlflow.org/docs/latest/tracking/)

## What changed from the course lab?

This is an adaptation of [MLflow Lab 1](https://github.com/raminmohammadi/MLOps/tree/main/Labs/Experiment_Tracking_Labs/Mlflow_Labs/Lab1), submitted as Lab 04 in this repository. The source lab introduces tracking with diabetes and wine quality regression examples. This version uses scikit-learn's built-in handwritten digit images, compares two decision trees, and saves a confusion matrix for each run. The dataset is included with scikit-learn. [Digits dataset](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html)

## 1. Install and train

Use Python 3.13. From the repository root, run these commands in your terminal.

```bash
cd lab_04
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python train.py
```

The script trains two trees, `depth-3` and `depth-8`. A larger maximum depth lets the tree ask more questions about the image's pixels before it guesses a digit. Both runs use the same training and test examples so you can see the effect of changing depth. Look for two scores and two saved model IDs in the terminal.

Reference results for the 450 test images

| Run | Test accuracy | Test macro F1 |
| --- | ---: | ---: |
| `depth-3` | 47.6% | 0.396 |
| `depth-8` | 81.3% | 0.814 |

## 2. Compare the runs in MLflow

From the same terminal, start the dashboard.

```bash
mlflow server --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5001
```

1. Open the local dashboard while the server is running. [Open MLflow](http://127.0.0.1:5001)
2. Open **Lab 04 - Handwritten Digits**, select both runs, and click **Compare**. Find `max_depth` and `test_accuracy`. Accuracy is the share of test images classified correctly. Macro F1 combines precision and recall for each digit, then averages the ten scores equally.
3. Open either run and go to **Artifacts → confusion_matrix.png**. Rows are the real digits and columns are the guesses. The diagonal counts correct guesses. An off-diagonal cell in row 3 and column 8 counts real 3s that the model guessed were 8s.

Press **Ctrl+C** in the terminal when you're done. Your runs are saved locally and will reappear when you restart the dashboard from this folder.

## 3. Try one change

After stopping the server, try another depth.

```bash
python train.py --depths 5
```

Restart the dashboard and compare the new `depth-5` run with the first two. Which run got the most digits right? Find one pair of digits it still mixed up.

## Submission

Submit the [IE7374-MLOps repository link](https://github.com/zoyaarief/IE7374-MLOps). The assignment is in [lab_04](https://github.com/zoyaarief/IE7374-MLOps/tree/main/lab_04).
