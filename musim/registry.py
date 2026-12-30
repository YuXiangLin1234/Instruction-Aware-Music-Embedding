"""Tiny name -> constructor registry, so models can be selected from the CLI by name and new
ones added with a single decorator."""


class Registry(dict):
    def __init__(self, kind: str):
        super().__init__()
        self.kind = kind

    def register(self, name: str):
        def deco(obj):
            if name in self:
                raise KeyError(f"{self.kind} '{name}' is already registered")
            self[name] = obj
            return obj

        return deco

    def get_or_raise(self, name: str):
        if name not in self:
            raise KeyError(f"Unknown {self.kind} '{name}'. Available: {sorted(self)}")
        return self[name]

    def build(self, name: str, **kwargs):
        return self.get_or_raise(name)(**kwargs)


MODELS = Registry("model")
