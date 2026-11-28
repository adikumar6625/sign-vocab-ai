from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

PROJECT = Path(__file__).resolve().parent.parent
DESTINATION = PROJECT / "output" / "sign-vocab-streamlit.zip"
FILES = {
    "requirements.txt": "deploy/streamlit/requirements.txt",
    "packages.txt": "deploy/streamlit/packages.txt",
    "hand_landmarker.task": "hand_landmarker.task",
    "seed/live_prototypes_normalized.pkl": "models/live_prototypes_normalized.pkl",
    "src/github_model_state.py": "src/github_model_state.py",
    "src/landmarks.py": "src/landmarks.py",
    "src/live_predictor.py": "src/live_predictor.py",
    "src/prototypes.py": "src/prototypes.py",
    "src/streamlit_app.py": "src/streamlit_app.py",
}


def main():
    for source in FILES.values():
        if not (PROJECT / source).is_file():
            raise FileNotFoundError(PROJECT / source)

    DESTINATION.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(DESTINATION, "w", compression=ZIP_DEFLATED) as package:
        for destination, source in FILES.items():
            package.write(PROJECT / source, destination)
    print(f"Packaged {len(FILES)} files in {DESTINATION}")


if __name__ == "__main__":
    main()
