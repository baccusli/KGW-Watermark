from watermark import generate_green_list

def test_watermark():
    vocabulary = ["cat", "dog", "bird", "fish", "tree", "house"]

    a = generate_green_list(vocabulary, "secret", "cat", 0.5)
    b = generate_green_list(vocabulary, "secret", "cat", 0.5)

    print(a)
    print(b)
    print(a == b)