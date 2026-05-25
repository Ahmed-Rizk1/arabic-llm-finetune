.PHONY: install train eval demo docker clean

install:
	pip install -r requirements.txt
	pip install gradio sacrebleu rouge-score

train:
	python run_pipeline.py

eval:
	python evaluate.py --n 50

demo:
	python app.py

docker:
	docker compose up --build

clean:
	rm -rf outputs/ wandb/ __pycache__/ src/__pycache__/
