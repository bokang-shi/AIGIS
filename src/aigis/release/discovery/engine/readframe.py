class Frame:
    def targets(self, arm):
        q = self.ids[arm]
        assert (self.ids["row"][q] == self.i).all()
        return self.ids["col"][q]

    def schema(self, mode):
        return {
            "chem": "c",
            "profile": "cp",
            "graph": "cpg",
            "bio": "cpgb",
            "null": "cpgs",
            "full": "cpgbm",
            "net": "gb",
            "relation": "pb",
            "local": "cpb",
            "sided": "cgb",
            "priority": "cpgm",
            "sign": "cpgbm",
        }[mode]
