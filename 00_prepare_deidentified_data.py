"""
Checklists in the Wild -- Step 0: build the de-identified analysis file.

Run by the study team only. Reads the two raw Qualtrics exports (labels, all
fields), pools them, derives a coarse region variable from platform geolocation,
then deletes IP address, latitude, longitude and every other identifying or
unused free-text field. The output CSV is the only data file shared.

Usage:
    python 00_prepare_deidentified_data.py RAW_EXPORT_1.xlsx RAW_EXPORT_2.xlsx
Output:
    checklists_in_the_wild_deidentified.csv
    codebook.csv
"""
import sys
import pandas as pd

RAW_FILES = sys.argv[1:3]


def load_export(path, tag):
    """Qualtrics label export: row 0 = column codes, row 1 = question text."""
    raw = pd.read_excel(path, header=None)
    codes, questions = list(raw.iloc[0]), list(raw.iloc[1])
    # The survey contains two items both coded Q20; the second is the closing
    # free-text narrative. Disambiguate as Q20__1.
    seen, new_codes = {}, []
    for c in codes:
        if c in seen:
            seen[c] += 1
            new_codes.append(f"{c}__{seen[c]}")
        else:
            seen[c] = 0
            new_codes.append(c)
    data = raw.iloc[2:].reset_index(drop=True)
    data.columns = new_codes
    data["distribution"] = tag
    return data, dict(zip(new_codes, questions))


def region(lat, lon):
    """Coarse region from geo-IP coordinates (fixed bounding boxes)."""
    if pd.isna(lat) or pd.isna(lon):
        return "Unknown"
    if 24 <= lat <= 50 and -125 <= lon <= -66:
        return "United States"
    if 50 < lat <= 72 and -141 <= lon <= -52:
        return "Canada"
    if -48 <= lat <= -9 and 112 <= lon <= 180:
        return "Australia/New Zealand"
    if 35 <= lat <= 72 and -25 <= lon <= 45:
        return "Europe"
    return "Other"


a, qa = load_export(RAW_FILES[0], "A")
b, qb = load_export(RAW_FILES[1], "B")
assert not set(a.ResponseId) & set(b.ResponseId), "duplicate ResponseIds across exports"
d = pd.concat([a, b], ignore_index=True)

lat = pd.to_numeric(d["LocationLatitude"], errors="coerce")
lon = pd.to_numeric(d["LocationLongitude"], errors="coerce")
d["region"] = [region(x, y) for x, y in zip(lat, lon)]

# --- remove identifiers and fields not used in analysis ---------------------
DROP = [
    "IPAddress", "LocationLatitude", "LocationLongitude",          # identifiers
    "RecipientLastName", "RecipientFirstName", "RecipientEmail",    # empty, but drop
    "ExternalReference", "StartDate", "EndDate",
    # free text not used in any analysis (may contain identifying detail)
    "Q6_5_TEXT", "Q8_4_TEXT", "Q11_9_TEXT", "Q32_5_TEXT", "Q20__1",
]
d = d.drop(columns=[c for c in DROP if c in d.columns])
# Q9_5_TEXT ("other" barrier) is kept: it is needed to verify the
# time-pressure coding reported in Results. It was reviewed and contains no
# names, places or other identifying detail.

d.to_csv("checklists_in_the_wild_deidentified.csv", index=False)

questions = {**qa, **qb}
questions.update({"distribution": "Survey distribution (A or B; identical instrument)",
                  "region": "Derived: coarse region from geo-IP before coordinates were deleted"})
pd.DataFrame({"column": d.columns,
              "question_text": [questions.get(c, "") for c in d.columns]}).to_csv("codebook.csv", index=False)
print(f"Wrote {len(d)} responses, {d.shape[1]} columns")
