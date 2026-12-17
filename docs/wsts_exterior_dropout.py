from .wsts_exterior import OUT,train
from .wsts_exterior_eval import compare

if __name__=="__main__":
    dest = OUT/"edge_dropout"
    train(dest,.5)
    compare(dest)
