.PHONY: train test app

train:
	python train_all.py

test:
	python -m pytest -q

app:
	streamlit run app.py
