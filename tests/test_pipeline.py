import matplotlib

matplotlib.use("Agg")

from app import SentimentAnalyzer  # noqa: E402


def test_train_and_predict_round_trip(tmp_path):
    analyzer = SentimentAnalyzer()
    df = analyzer.generate_sample_data(400)
    accuracy = analyzer.train_model(df)
    assert accuracy > 0.7

    label, confidence = analyzer.predict_sentiment("Absolutely fantastic, I loved every minute.")
    assert label == "positive"
    assert 0.5 <= confidence <= 1.0

    model = tmp_path / "model.pkl"
    analyzer.save_model(str(model))
    fresh = SentimentAnalyzer()
    fresh.load_model(str(model))
    assert fresh.predict_sentiment("Terrible, boring, a complete waste of time.")[0] == "negative"


def test_preprocess_handles_missing_text():
    assert SentimentAnalyzer().preprocess_text(None) == ""


def test_streamlit_app_loads_without_errors():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file("../lit.py", default_timeout=60).run()
    assert not at.exception
