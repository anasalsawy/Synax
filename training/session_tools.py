"""The host's four tools, really executed inside one folder, and the turns of the check session."""
import ast, json, operator, pathlib
BOX = pathlib.Path("project")
def use(box):
    """Where the host's files are; made fresh."""
    global BOX
    BOX = pathlib.Path(box).resolve()
    setup()
# ---- the host's tools, really executed inside one folder
def inside(path):
    p = (BOX / str(path).lstrip("/")).resolve()
    if p != BOX and BOX not in p.parents: raise ValueError("outside the project folder")
    return p
OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}
def arith(n):
    if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)): return n.value
    if isinstance(n, ast.BinOp) and type(n.op) in OPS: return OPS[type(n.op)](arith(n.left), arith(n.right))
    raise ValueError("only + - * / on numbers")
def execute(name, a):
    try:
        if name == "list_files": return "\n".join(sorted(p.name for p in BOX.iterdir()))
        if name == "read_file": return inside(a["path"]).read_text()
        if name == "write_file":
            inside(a["path"]).write_text(a["content"]); return f"wrote {len(a['content'])} characters"
        if name == "calculate": return str(arith(ast.parse(a["expression"], mode="eval").body))
        return f"error: no tool {name}"
    except Exception as e:
        return f"error: {type(e).__name__}: {e}"
def fn(name, desc, **props):
    return {"type": "function", "function": {"name": name, "description": desc, "parameters": {
        "type": "object", "properties": {k: {"type": "string", "description": v} for k, v in props.items()},
        "required": list(props)}}}
TOOLS = [fn("list_files", "List the files in the project folder"),
         fn("read_file", "Read a file in the project folder", path="file name"),
         fn("write_file", "Write a file in the project folder", path="file name", content="text to write"),
         fn("calculate", "Do arithmetic", expression="for example 12*4+3")]
TURNS = ["What files are in my project folder?",
         "Read notes.txt and tell me the launch deadline.",
         "Open sales.csv and work out the total revenue.",
         "Write a file called summary.txt containing the deadline and the total revenue.",
         "Read summary.txt back to me.",
         "Compare config_a.json and config_b.json and tell me what is different.",
         "In one sentence, no tools: why do deadlines matter?",
         "What was the first thing I asked you in this conversation?"]

def setup():
    BOX.mkdir(parents=True, exist_ok=True)
    for p in BOX.iterdir(): p.unlink()
    (BOX / "notes.txt").write_text("Project Falcon.\nLaunch deadline: 14 March.\nOwner: Mona.\n")
    (BOX / "sales.csv").write_text("item,revenue\nwidgets,1200\ngadgets,850\ncables,430\n")
    (BOX / "config_a.json").write_text('{"region": "cairo", "workers": 2, "debug": false}\n')
    (BOX / "config_b.json").write_text('{"region": "cairo", "workers": 5, "debug": true}\n')

