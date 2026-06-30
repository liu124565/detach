from uvicorn import run


if __name__ == "__main__":
    run("app:app", host="127.0.0.1", port=8001, reload=False, log_config=None)
