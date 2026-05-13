# Demo / offline USDA-shaped samples

These JSON files mirror the shape of FoodData Central `/food/{fdcId}` responses so `scripts/build_knowledge.py --offline` can populate the **USDA** Chroma collection **without** calling the FDC API.

They use **IDs in the 991xxx range reserved for this project** (not official USDA FDC IDs). For graded work or production, build with a real `FDC_API_KEY` instead so citations point to live FDC records.
