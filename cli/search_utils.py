import json


def importData(filePath):
    try: 
        with open(filePath, "r", encoding="utf-8") as file:
            data = json.load(file)
            return data
    except FileNotFoundError:
        print(f"Error: File {filePath} does not exist")
    except json.JSONDecodeError:
        print("Error: file contains invalid json formatting")

