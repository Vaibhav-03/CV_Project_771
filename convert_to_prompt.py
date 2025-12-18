import argparse
import json
import numpy 

def get_parser():
    parser = argparse.ArgumentParser(
        description="Convert scene graphs into progressive, detailed prompts."
    )
    parser.add_argument(
        "--scene_graph_file",
        type=str,
        required=False,
        default="scene_graphs_output/complex_train_scene_graphs.json",
        help="Path to a JSON file containing one or more scene graphs."
    )
    parser.add_argument(
        "--output_file",
        type=str,
        default=None,
        help="Optional output file to save generated prompts."
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="progressive",
        choices=["progressive", "detailed"],
        help="Type of prompt to generate."
    )
    return parser


def read_json(path):
    """Reads a JSON file containing a list of scene graphs."""
    with open(path, "r") as f:
        data = json.load(f)
    return data


def build_refined_prompt(scene_description):
    """
    scene_graph: dict with keys {"objects": [...], "relations": [...]}
    """

    obj_map = {}
    scene_graph = scene_description["scene_graph"]
    for obj in scene_graph["objects"]:
        obj_desc = obj["name"]

        # Build attribute phrase
        if "attributes" in obj and obj["attributes"]:
            attrs = []
            for attr_type, values in obj["attributes"].items():
                for v in values:
                    # shape → "rectangular mirror"
                    if attr_type == "shape":
                        attrs.append(v)
                    else:
                        attrs.append(f"{v} {attr_type}")
            if attrs:
                obj_desc = f"{', '.join(attrs)} {obj['name']}"

        obj_map[obj["id"]] = obj_desc

    relations = []
    for rel in scene_graph["relations"]:
        s = obj_map[rel["subj"]]
        o = obj_map[rel["obj"]]
        p = rel["pred"]
        relations.append(f"The {s} is {p} the {o}.")

    refined = " ".join(relations)
    return refined


# Sample testing (Need to Update)
if __name__ == "__main__":
    args = get_parser().parse_args()

    L = read_json(args.scene_graph_file)
    refined = build_refined_prompt(L[0])

    # Output
    if args.output_file:
        with open(args.output_file, "w") as f:
            f.write(refined + "\n")
    else:
        print(refined)
