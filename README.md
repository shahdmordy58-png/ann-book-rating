# Predicting book ratings with a neural network

A book recommender needs a book's average rating as one of its inputs, but a
newly published book has no rating yet. This project trains a small neural
network to fill that gap: it predicts a book's average rating on the 0-5 scale
from information that exists before any reader rates it.

Course project for AI312 Computational Intelligence (mini project 3).

## Data

[goodbooks-10k](https://github.com/zygmuntz/goodbooks-10k): 10,000 books with
their Goodreads average rating. `books.csv` is included so the script runs out
of the box.

## Features

Seven inputs per book:

- the author's mean rating on their **other** books (leave-one-out, so a book
  never helps predict itself)
- how many books that author has
- the book's popularity (ratings count)
- original publication year
- number of editions
- title length

## Model

`MLPRegressor` with two hidden layers (64, 32), ReLU, Adam, learning rate
0.0001, early stopping on a validation split (patience 30, best weights kept).
Features are standardised with `StandardScaler`. Training stopped after 62
epochs.

## Results

Tested on 2,000 books never seen during training:

| Model | R-squared | MAE | RMSE |
| --- | --- | --- | --- |
| Baseline (always predict the mean) | -0.001 | 0.197 | 0.248 |
| Linear regression | +0.683 | 0.093 | 0.139 |
| MLPRegressor (64, 32) | +0.686 | 0.098 | 0.139 |

- **Ablation:** without the author features R-squared falls to 0.167 and MAE
  rises to 0.180, so the author's track record carries most of the signal.
- **Second experiment:** the same features through an `MLPClassifier` that sorts
  books into low / medium / high rating tiers reaches 75.1% accuracy, against
  73.9% for multinomial logistic regression.
- **Honest reading of the numbers:** the network barely beats linear regression
  (0.686 against 0.683). With these features the relationship is close to
  linear, and the value here is the feature construction and the ablation, not
  the extra capacity of the network.

## Files

```
ann_book_rating.py          the experiment, start to finish
books.csv                   the dataset
fig1_learning_curve.png     loss and validation R-squared per epoch
fig2_prediction_scatter.png predicted against actual rating
fig3_ablation.png           with and without author features
fig4_confusion.png          tier classification confusion matrix
```

## Running it

```
pip install numpy pandas matplotlib scikit-learn
python ann_book_rating.py
```

The script reads `books.csv` from its own folder, trains both models, writes the
four figures next to itself, and prints the metrics table.
