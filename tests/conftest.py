from hypothesis import settings

# no on-disk example database: the container runs tests from a read-only tree
settings.register_profile("default", database=None, deadline=None)
settings.load_profile("default")
