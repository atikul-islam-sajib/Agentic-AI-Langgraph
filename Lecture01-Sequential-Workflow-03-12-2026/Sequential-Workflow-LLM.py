class HelloWorld:
    def __init__(self, hello_word: str):
        self.hello_word = hello_word

    def print(self):
        return self.hello_word


if __name__ == "__main__":
    hello_world = "Hello World".title()
    obj = HelloWorld(hello_word=hello_world)

    print("This is the {} from the class".format(obj.print()))
