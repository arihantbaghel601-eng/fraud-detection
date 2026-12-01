export PYTHONPATH := src

train:   ; python -m fraud.train
test:    ; python -m unittest discover -s tests -v
stream:  ; python -m fraud.stream_sim --n 20000
serve:   ; HISTORY_CSV=data/transactions.csv uvicorn fraud.api:app --port 8000
docker:  ; docker build -t fraud-detection . && docker run -p 8000:8000 fraud-detection
