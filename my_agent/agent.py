from google.adk.agents.llm_agent import Agent


def lookup_sku_stock(sku: str) -> dict:
    """Look up retail inventory count for a product SKU."""
    inventory = {"DFI-101": 42, "DFI-205": 0}
    return {"sku": sku, "in_stock": inventory.get(sku, 0)}


root_agent = Agent(
    model='gemini-3.8-flash',
    name='root_agent',
    description='A retail assistant that checks SKU inventory.',
    instruction='Use lookup_sku_stock whenever the user asks about product stock.',
    tools=[lookup_sku_stock],
)