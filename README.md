Lines to start server: 

export DEEPL_API_KEY="YOUR_NEW_DEEPL_KEY"
export HF_TOKEN="YOUR_HF_TOKEN"
uvicorn translation_server:app --host 0.0.0.0 --port 8000

Line to start the program:

python3 combined_translate_emotion --mic --display
(Note: the target language may be changed using --target-lang [LANGUAGE CODE])
