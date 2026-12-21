"""Start the local review desk from a clean clone or an extracted ZIP."""
import argparse


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    if not 1024 <= args.port <= 65535:
        parser.error("--port must be between 1024 and 65535.")
    try:
        import uvicorn
    except ImportError:
        parser.exit(1, "Install dashboard dependencies: python -m pip install -r requirements-web.txt\n")
    uvicorn.run("backend.main:app", host="127.0.0.1", port=args.port, workers=1, proxy_headers=False)


if __name__ == "__main__":
    main()
