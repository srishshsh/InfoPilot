import pandas as pd
import re
import unicodedata

df = pd.read_csv("evaluation/extracted_pages.csv")

df["text"] = df["text"].fillna("")

print("RAW DATASET")
print("Dataset shape:", df.shape)
print("Total pages:", len(df))
print("Missing values:", df.isnull().sum())
print("Total words:", df["word_count"].sum())

print("\nFirst five rows:")
print(df.head())

REPAIRS = {
    "thePreferred": "the Preferred",
    "identify362": "identify 362",
    "identifying362": "identifying 362",
    "into41": "into 41",
    "providingany": "providing any",
    "Especiallyincomputervisiontasks":
        "Especially in computer vision tasks",
    "evaluationthroughqualitativeinspectionofafewexamplescanbe":
        "evaluation through qualitative inspection of a few examples can be"
}

APPLY_REPAIRS = False


def clean_text(text, page_number):

    # 1. Normalize Unicode characters
    text = unicodedata.normalize("NFC", text)

    # 2. Replace non-breaking spaces
    text = text.replace("\u00a0", " ")

    # 3. Remove soft hyphens
    text = text.replace("\u00ad", "")

    # 4. Split text into individual lines
    lines = text.splitlines()

    # 5. Remove the repeated VXAI header
    header = (
        "Published in Transactions on "
        "Machine Learning Research (01/2026)"
    )

    if lines and lines[0].strip() == header:
        lines.pop(0)

    # 6. Remove the page-number footer
    if lines and lines[-1].strip() == str(page_number):
        lines.pop()

    # 7. Join the remaining lines
    text = "\n".join(lines)

    # 8. Remove unnecessary spaces and tabs
    text = re.sub(r"[ \t]+", " ", text)

    # 9. Reduce excessive blank lines
    text = re.sub(r"\n{3,}", "\n\n", text)

    # 10. Correct verified extraction errors
    if APPLY_REPAIRS:
        for wrong, correct in REPAIRS.items():

            pattern = (
                r"(?<!\w)" + re.escape(wrong) + r"(?!\w)"
            )

            text = re.sub(pattern, correct, text)

    return text.strip()

# Preserve the original dataset
cleaned_df = df.copy()

# Apply preprocessing to every page
cleaned_df["cleaned_text"] = cleaned_df.apply(
    lambda row: clean_text(
        row["text"],
        row["page_number"]
    ),
    axis=1
)

# Calculate word counts after preprocessing
cleaned_df["cleaned_word_count"] = (
    cleaned_df["cleaned_text"]
    .apply(lambda text: len(text.split()))
)

# Calculate changes in word count
cleaned_df["word_count_change"] = (
    cleaned_df["cleaned_word_count"]
    - cleaned_df["word_count"]
)

# Identify pages that were modified
cleaned_df["modified"] = (
    cleaned_df["text"] != cleaned_df["cleaned_text"]
)

print("\nPREPROCESSING COMPLETED")
print("Original words:", df["word_count"].sum())

print(
    "Cleaned words:",
    cleaned_df["cleaned_word_count"].sum()
)

print(
    "Modified pages:",
    cleaned_df["modified"].sum()
)

# --------------------------------
# DATA VALIDATION
# --------------------------------

assert len(df) == len(cleaned_df), "Page count changed!"

assert df["page_number"].equals(
    cleaned_df["page_number"]
), "Page numbers changed!"

empty_pages = cleaned_df[
    cleaned_df["cleaned_text"].str.strip() == ""
]

print("\nQUALITY CHECKS")
print("Total pages:", len(cleaned_df))
print("Empty pages:", len(empty_pages))

# --------------------------------
# SAVE CLEANED DATASET
# --------------------------------

final_df = cleaned_df[
    ["page_number", "cleaned_text", "cleaned_word_count"]
].rename(columns={
    "cleaned_text": "text",
    "cleaned_word_count": "word_count"
})

final_df.to_csv(
    "evaluation/cleaned_pages.csv",
    index=False
)

# --------------------------------
# SAVE PREPROCESSING REPORT
# --------------------------------

report = cleaned_df[[
    "page_number",
    "word_count",
    "cleaned_word_count",
    "word_count_change",
    "modified"
]]

report.to_csv(
    "evaluation/preprocessing_report.csv",
    index=False
)

print("\nFiles saved successfully!")

# --------------------------------
# BEFORE AND AFTER COMPARISON
# --------------------------------

print("\nBEFORE CLEANING:")
print(df.iloc[0]["text"][:1500])

print("\nAFTER CLEANING:")
print(cleaned_df.iloc[0]["cleaned_text"][:1500])
# Save the cleaned dataset
final_df = cleaned_df[
    ["page_number", "cleaned_text", "cleaned_word_count"]
].rename(columns={
    "cleaned_text": "text",
    "cleaned_word_count": "word_count"
})

final_df.to_csv(
    "evaluation/cleaned_pages.csv",
    index=False
)

print("Cleaned dataset saved successfully!")