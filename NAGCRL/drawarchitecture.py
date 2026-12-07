import pickle


outfile = '/home/xiejr/lightnag/best20_201.pkl'
with open(outfile, 'r') as f:
    test_data = pickle.load(f)
    print(test_data)