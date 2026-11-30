# Lab 05 — Serve a wine classifier with FastAPI

This lab trains a decision tree, saves it locally, and loads it when the FastAPI server starts. The course lab uses Iris flowers. This version takes three measurements from scikit-learn’s built-in Wine dataset (alcohol, flavanoids, and proline) and returns the predicted wine class (0, 1, or 2). [Course FastAPI lab](https://github.com/raminmohammadi/MLOps/tree/main/Labs/API_Labs/FastAPI_Labs) · [Wine dataset](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_wine.html)

## Install, train, and start the API

Use Python 3.13. Run these commands from the repository root.

```bash
cd lab_05
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python train.py
python -m uvicorn app:app
```

Training creates `wine_model.joblib` and prints the test accuracy. The reference run scored 88.9% on 36 held-out wines. The dataset comes with scikit-learn, so training needs no separate dataset download.

## Try a prediction

1. Open [the API docs](http://127.0.0.1:8000/docs) while the server is running.
2. Expand **POST /predict**, click **Try it out**, and click **Execute** using the prefilled example.
3. Look for HTTP 200 and `{"wine_class": 0}`. Try removing `proline` and running it again to see FastAPI return HTTP 422 for a missing measurement.

You can also open [the health endpoint](http://127.0.0.1:8000/health) to confirm the model is loaded. Press **Ctrl+C** in the terminal to stop the server.

## Submission

Submit the [IE7374-MLOps repository link](https://github.com/zoyaarief/IE7374-MLOps). The assignment is in [lab_05](https://github.com/zoyaarief/IE7374-MLOps/tree/main/lab_05).
