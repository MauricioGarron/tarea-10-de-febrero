import h5py
import cv2
import numpy as np
from mi_red import MiRedNCapas
from mi_utilidades import cargar_mis_pesos, predecir_manual

def entrenar():
    with h5py.File("digitos.h5", "r") as f:
        X = np.array(f["X"])
        y = np.array(f["y"]).reshape(-1)
        y[y==10] = 0

    topologia = [400, 50, 25, 10]
    red = MiRedNCapas(topologia, lambda_reg=1.0)

    thetas = red.entrenar(X, y, epochs=2000, alpha=1.0)

    np.savez("mis_pesos.npz", *thetas)
    print("Modelo guardado.")

def predecir_imagen(thetas):
    img = cv2.imread("prueba03.jpg")
    gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gris = cv2.GaussianBlur(gris, (5,5), 0)
    _, bn = cv2.threshold(gris, 90, 255, cv2.THRESH_BINARY_INV)

    contornos,_ = cv2.findContours(bn, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cajas = [cv2.boundingRect(c) for c in contornos]
    cajas.sort()

    for x,y,w,h in cajas:
        cv2.rectangle(img, (x,y), (x+w,y+h),(0,255,0),2)
        espacio = int(h*1.6)
        yc = y+h//2 - espacio//2
        xc = x+w//2 - espacio//2

        yc = max(0,yc)
        xc = max(0,xc)

        dig = bn[yc:yc+espacio, xc:xc+espacio]
        if dig.size==0: continue

        dig = cv2.resize(dig, (20,20))
        dig = dig/255.0
        dig = dig.T.reshape(-1)

        num, conf = predecir_manual(dig, thetas)
        cv2.putText(img, f"{num} ({int(conf*100)}%)",
                    (x,y-5), cv2.FONT_HERSHEY_SIMPLEX, 0.8,(0,255,0),2)

    cv2.imshow("Prediccion", img)
    cv2.waitKey()
    cv2.destroyAllWindows()

if __name__=="__main__":
    pesos = cargar_mis_pesos()
    if pesos is None:
        entrenar()
        pesos = cargar_mis_pesos()

    predecir_imagen(pesos)
