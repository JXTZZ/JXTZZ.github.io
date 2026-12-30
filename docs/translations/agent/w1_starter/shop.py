"""A1 的只读工具数据与注册表骨架。"""

from agent import JsonObject, ToolSpec, ToolFailure


INVENTORY = {
    "A100": {"stock": 5, "unit_weight_g": 750},
    "B200": {"stock": 0, "unit_weight_g": 400},
}
BASE_FEE_FEN = {"local": 600, "remote": 1000}

INVENTORY_SCHEMA = {
    "type": "object",
    "properties": {
        "sku": {
            "type": "string"
        }
    },
    "required": ["sku"],
    "additionalProperties": False
}

SHIPPING_SCHEMA = {
    "type": "object",
    "properties": {
        "destination": {
            "type": "string",
            "enum": ["local", "remote"]
        },
        "weight_g": {
            "type": "integer",
            "minimum": 1
        }
    },
    "required": ["destination", "weight_g"],
    "additionalProperties": False
    }

def get_inventory(sku: str) -> JsonObject:
    if sku not in INVENTORY:
        raise ToolFailure("SKU_NOT_FOUND", f"SKU {sku} not found")
    return {
        "sku": sku,
        "stock": INVENTORY[sku]["stock"],
        "unit_weight_g": INVENTORY[sku]["unit_weight_g"]
    }


def quote_shipping(destination: str, weight_g: int) -> JsonObject:
    fee_fen = 0
    if destination == "local":
        fee_fen = BASE_FEE_FEN["local"]
    elif destination == "remote":
        fee_fen = BASE_FEE_FEN["remote"]
    else:
        raise ToolFailure("INVALID_DESTINATION", f"Invalid destination: {destination}")
    fee_fen += (weight_g - 1) // 500 * 200
    return {
        "currency": "CNY",
        "fee_fen": fee_fen
    }


def make_registry() -> dict[str, ToolSpec]:
    registry = {
        "get_inventory": ToolSpec("根据商品SKU查询库存和单件重量", INVENTORY_SCHEMA, get_inventory),
        "quote_shipping": ToolSpec("根据目的地和商品重量计算运费", SHIPPING_SCHEMA, quote_shipping)
    }
    return registry
