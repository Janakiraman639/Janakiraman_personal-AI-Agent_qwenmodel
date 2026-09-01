import json

path = "data/personal_dataset.jsonl"

print("=" * 70)
print("CHECKING PERSONAL DATASET")
print("=" * 70)

valid = 0
invalid = 0

with open(path, "r", encoding="utf-8") as file:

    for line_number, line in enumerate(file, start=1):

        line = line.strip()

        if not line:
            continue

        try:
            json.loads(line)
            valid += 1

        except json.JSONDecodeError as error:

            invalid += 1

            print("\n" + "=" * 70)
            print("INVALID JSON")
            print("=" * 70)

            print(f"Line number : {line_number}")
            print(f"Column      : {error.colno}")
            print(f"Error       : {error.msg}")

            print("\nFull problematic line:")
            print(line)

            print("\nAround the error:")

            start = max(0, error.colno - 80)
            end = min(len(line), error.colno + 80)

            print(line[start:end])

print("\n" + "=" * 70)
print("DATASET CHECK COMPLETE")
print("=" * 70)

print(f"Valid records   : {valid}")
print(f"Invalid records : {invalid}")
print(f"Total records   : {valid + invalid}")