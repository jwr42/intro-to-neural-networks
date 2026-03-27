# /// script
# requires-python = ">=3.13"
# dependencies = [
#     "altair>=6.0.0",
#     "kagglehub>=1.0.0",
#     "marimo>=0.20.2",
#     "polars>=1.39.3",
#     "pyzmq>=27.1.0",
#     "scikit-learn>=1.8.0",
# ]
# ///

import marimo

__generated_with = "0.20.4"
app = marimo.App(width="medium")

with app.setup:
    # Initialization code that runs before all other cells
    import marimo as mo
    import polars as pl
    import altair as alt
    from sklearn.model_selection import train_test_split
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.neural_network import MLPClassifier
    import kagglehub


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Introduction to Neural Networks - Film Review Sentiment Classifier

    This notebook trains a basic neural network used to classify the sentiment of film reviews.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## **Step 1:** Import Data

    A large labelled dataset of film reviews is imported into a data frame using the Polars library. The dataset is labelled with a column entitled sentiment, which can take one of two values: “positive” or “negative”. This will be the expected output that the Neural Network will later be trained to predict. Using the sample method, the section of the notebook also returns five randomly selected reviews from the dataset.
    """)
    return


@app.cell
def _():
    # Download latest version
    DATA_PATH = kagglehub.dataset_download("lakshmi25npathi/imdb-dataset-of-50k-movie-reviews")

    # dataset source: https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews
    df = pl.read_csv(DATA_PATH + "\\IMDB Dataset.csv")

    # inspect a sample of 5 reviews
    df.sample(5)
    return (df,)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## **Step 2:** Test Train Split & Data Transformation

    The full dataset is split into train and test datasets using one of the Scikit-learn library's functions. One of the library's other functions, a feature extraction function, is then used to transform the film reviews into document frequency counts for any words that appear in over 0.1% of the reviews.
    """)
    return


@app.cell
def _(df):
    # assign X & y to features (reviews) & target (sentiment) respectively
    X, y = df["review"], df["sentiment"]

    # split the data into training and testing data
    X_train, X_test, y_train, y_test = train_test_split(X, y, train_size=0.8, stratify=y, random_state=42)

    # create a vectorizer to transform the reviews into something suitable for the input layer
    vectorizer = TfidfVectorizer(min_df=0.001, max_df=0.999, stop_words="english")

    # fit the vectorizer the training data and transform it
    X_train = vectorizer.fit_transform(X_train)

    # transform the test data using the same vectorizer
    X_test = vectorizer.transform(X_test)
    return X_test, X_train, vectorizer, y_test, y_train


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## **Step 3:** Train the Neural Network

    Using the Multilayer Perceptron Classifier Neural Network from the Scikit-learn library, the training data is used to determine the best weights for the Neural Network so that the value of the loss function in minimised. The activation argument determines how the neuron values are calculated, and the solver argument determines how the model weights are adjusted in each iteration to minimise the loss function.
    """)
    return


@app.cell
def _(X_train, y_train):
    # train the neural network
    model = MLPClassifier(
        random_state=42, 
        activation="relu", 
        solver="adam", 
        verbose=True
    ).fit(X_train, y_train)
    return (model,)


@app.cell
def _(model):
    loss_curve_df = pl.DataFrame(model.loss_curve_)
    loss_curve_df = loss_curve_df.rename({"column_0":"Loss Function"})
    loss_curve_df = loss_curve_df.with_row_index("Iteration", offset=1)
    alt.Chart(loss_curve_df).mark_line().encode(y="Loss Function", x="Iteration")
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## **Step 4:** Evaluate Performance

    The accuracy score of the Neural Network is calculated from the test dataset, using a simple calculation of the total number of correct predictions divided by the total number of predictions made by the model (expressed as a percentage).
    """)
    return


@app.cell
def _(X_test, model, y_test):
    mo.md(f"Neural Network accuracy score: **{model.score(X_test, y_test) * 100:.1f}%**")
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## **Step 5:** Predict Sentiment

    The Neural Network can be used to perform predictions on the sentiment of new reviews by inputting a new review into the model using the code below.
    """)
    return


@app.cell
def _(model, vectorizer):
    positive_review = "This film was a triumph! The acting was terrific and I still have the soundtrack stuck in my head"

    # output the neural network prediction of the review sentiment
    X_positive_review = vectorizer.transform([positive_review])
    mo.md(f'''
    The review: **"{positive_review}"**.  
    The Neural Network predicts this review is: **{model.predict(X_positive_review)[0]}**.
    ''')
    return


@app.cell
def _(model, vectorizer):
    negative_review = "One of the worst film's I've ever seen, I think I fell asleep halfway through it was so dull"

    # output the neural network prediction of the review sentiment
    X_negative_review = vectorizer.transform([negative_review])
    mo.md(f'''
    The review: **"{negative_review}"**.  
    The Neural Network predicts this review is: **{model.predict(X_negative_review)[0]}**.
    ''')
    return


@app.cell
def _(model, vectorizer):
    neutral_review = "I guess it was good, some great acting but the plot was pretty boring"

    # output the neural network prediction of the review sentiment
    X_neutral_review = vectorizer.transform([neutral_review])
    mo.md(f'''
    The review: **"{neutral_review}"**.  
    The Neural Network predicts this review is: **{model.predict(X_neutral_review)[0]}**.
    ''')
    return


if __name__ == "__main__":
    app.run()
