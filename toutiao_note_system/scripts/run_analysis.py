from app.analyze_notes import build_analysis
import json

def main():
    result = build_analysis()
    print(json.dumps(result, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
