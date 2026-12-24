from dotenv import load_dotenv
import os
load_dotenv()

def main():
  pass


if __name__ == "__main__":
  print("Hello")
  print(os.getenv("GEMINI_API_KEY"))