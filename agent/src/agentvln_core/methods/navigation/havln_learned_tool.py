from agentvln_core.methods.navigation.tools.base import (
    PermissionLevel, ToolCategory, ToolContext,
    ToolMetadata, ToolRegistry, ToolResult,
)


class HAVLNLearnedNavigateTool:
    metadata = ToolMetadata(
        name="havln_local_navigate",
        category=ToolCategory.NAVIGATION,
        description=(
            "Use the learned NoMaD policy to approach a visible "
            "local target. point=[x,y] is NORMALIZED on the latest RGB image. "
            "Executes a bounded number of actual HA-VLN atomic actions, with "
            "fresh RGB history and configured forward checks. Local reached is a "
            "policy prediction, not task completion. Never executes task STOP."
        ),
        parameters_schema={
            "type": "object",
            "properties": {
                "observation_id": {"type": "string"},
                "point": {
                    "type": "array", "items": {"type": "number"},
                    "minItems": 2, "maxItems": 2,
                },
                "expected_step": {"type": "integer"},
                "max_atomic_steps": {
                    "type": "integer", "minimum": 1, "maximum": 32, "default": 10,
                },
            },
            "required": ["observation_id", "point", "expected_step"],
        },
        allowed_nav_modes={"mapless"},
        permission=PermissionLevel.MUTATING,
    )

    def execute(self, args: dict, ctx: ToolContext) -> ToolResult:
        body = ctx.bridge.call("havln_local_navigate", args)
        failed = body["status"] in {"execution_error", "policy_error"}
        return ToolResult(
            ok=not failed, body=body, error=body["reason"] if failed else None,
        )


ToolRegistry.register(HAVLNLearnedNavigateTool())
