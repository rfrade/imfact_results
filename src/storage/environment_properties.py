
class EnvironmentProperties:
    """ returns properties from env """

    properties = None

    @classmethod
    def _load_properties(cls, env_path=None):
        if cls.properties is not None:
            return cls.properties

        if env_path:
            lines = open(f"../{env_path}/.env").read().split("\n")
        else:
            lines = open(f"../.env").read().split("\n")

        properties = {}
        for line in lines[0:(len(lines)-1)]:
            name = line.split("=")[0].strip()
            value = line.split("=")[1].strip()
            properties[name] = value
        cls.properties = properties
        return properties

    @classmethod
    def get_property(cls, property_name: str, env_path: str = None):
        if not cls.properties:
            cls._load_properties(env_path)
        return cls.properties[property_name]

"""
class EnvironmentProperties:

    def __init__(self, properties_path=None):

        if properties_path:
            lines = open(f"{properties_path}/.env").read().split("\n")
        else:
            lines = open(f".env").read().split("\n")

        properties = {}
        for line in lines[0:(len(lines)-1)]:
            name = line.split("=")[0].strip()
            value = line.split("=")[1].strip()
            properties[name] = value
        self.properties = properties

    def get_property(self, property_name: str) -> str:
        return self.properties[property_name]

"""