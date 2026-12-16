"""Builders for synthetic inputs shared by several test modules."""


def make_doc(name: str = "img-0001", **attrs: str) -> dict:
    attributes = {"weather": "rainy", "scene": "city street", "timeofday": "night"} | attrs
    return {
        "name": name,
        "attributes": attributes,
        "frames": [
            {
                "timestamp": 10000,
                "objects": [
                    {
                        "category": "person",
                        "id": 0,
                        "attributes": {"occluded": True, "truncated": False},
                        "box2d": {"x1": 1.0, "y1": 2.0, "x2": 3.0, "y2": 4.0},
                    },
                    {
                        "category": "person",
                        "id": 1,
                        "attributes": {"occluded": False, "truncated": False},
                        "box2d": {"x1": 5.0, "y1": 6.0, "x2": 7.0, "y2": 8.0},
                    },
                    {
                        "category": "traffic light",
                        "id": 2,
                        "attributes": {"occluded": False, "truncated": True},
                        "box2d": {"x1": 9.0, "y1": 1.0, "x2": 10.0, "y2": 2.0},
                    },
                    {
                        "category": "lane/single white",
                        "id": 3,
                        "attributes": {},
                        "poly2d": [[241.1, 697.9, "L"], [300.0, 500.0, "L"]],
                    },
                ],
            }
        ],
    }
