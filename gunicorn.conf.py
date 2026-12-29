# Read by gunicorn when it starts from the project root (Render: gunicorn app.server:app).
# One worker, because each worker loads the whole app (about 255 MB, plus about 75 MB for the mood model
# of notebook 12) and the free plan has 512 MB.
# Its threads share that memory and are enough to wait for Deezer while other visitors are served.
workers = 1
threads = 4
timeout = 60
