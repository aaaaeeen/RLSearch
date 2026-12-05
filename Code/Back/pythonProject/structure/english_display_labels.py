"""English wording for readable facts. Conversion rules keep their source labels."""

HOUSE_DATASET = "ds_cd4be4c1fa"

HOUSE_LABELS = {
    "toward": {
        "南北向": "North–south facing",
        "东西向": "East–west facing",
        "东向": "East-facing",
        "南向": "South-facing",
        "西向": "West-facing",
        "北向": "North-facing",
        "东南向": "Southeast-facing",
        "东北向": "Northeast-facing",
        "西南向": "Southwest-facing",
        "西北向": "Northwest-facing",
    },
    "floor_category": {
        "高层": "Upper floor",
        "中层": "Mid-level",
        "低层": "Lower floor",
    },
}


def english_value_label(dataset_id: str, column: str, label: str) -> str:
    if dataset_id != HOUSE_DATASET:
        return label
    return HOUSE_LABELS.get(column, {}).get(label, label)
