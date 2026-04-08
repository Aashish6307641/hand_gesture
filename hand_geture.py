import numpy as np
import cv2
import math

cap=cv2.VideoCapture(0)
while cap.isOpened():
    ret ,frame=cap.read()
    cv2.rectangle(frame,(100,100),(300,300),(0,255,),0)
    #gray =cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
    crop_img=frame[100:300,100:300]
    blur=cv2.GaussianBlur(crop_img,(3,3),0)
    #blur = cv.bilateralFilter(crop_img,9,75,75)
    
    hsv=cv2.cvtColor(blur,cv2.COLOR_BGR2HSV)
    
    mask2=cv2.inRange(hsv,np.array([2,0,0]),np.array([20,255,255]))
    kernel=np.ones((5,5))
    
    dilation=cv2.dilate(mask2,kernel,iterations=3)
    erosion=cv2.erode(dilation,kernel,iterations=3)
    
    filtered=cv2.GaussianBlur(erosion,(3,3),0)    
    p,thresh=cv2.threshold(filtered,100,255,0)
    cv2.imshow("threshold img", thresh)
    
    contours,hierarchy=cv2.findContours(thresh.copy(),cv2.RETR_TREE,cv2.CHAIN_APPROX_SIMPLE)
    
    try:
        contour=max(contours,key=lambda x:cv2.contourArea(x))
        
        x,y,w,h=cv2.boundingRect(contour)
        cv2.rectangle(crop_img,(x,y),(x+w,y+h),(0,0,255),0)
        
        hull=cv2.convexHull(contour)
        
        drawing=np.zeros(crop_img.shape,np.uint8)
        #drawing= cv.bilateralFilter(drawing,9,75,75)
        
        cv2.drawContours(drawing,[contour],-1,(0,255,0),0)
        cv2.drawContours(drawing,[hull],-1,(0,0,255),0)
            
        hull=cv2.convexHull(contour,returnPoints=False)
        defects=cv2.convexityDefects(contour,hull)
        
        count_defects=0
        
        for i in range(defects.shape[0]):
            s,e,f,d=defects[i,0]
            start=tuple(contour[s][0])
            end=tuple(contour[e][0])
            far=tuple(contour[f][0])
            
            a=math.sqrt((end[0]-start[0])**2+(end[1]-start[1])**2)
            b=math.sqrt((far[0]-start[0])**2+(far[1]-start[1])**2)
            c=math.sqrt((end[0]-far[0])**2+(end[1]-far[1])**2)
            angle=(math.acos((b**2+c**2-a**2)/(2*b*c))*180)/3.14
            
            if angle<=90:
                count_defects+=1
                cv2.circle(crop_img,far,1,[0,0,255],-1)
            cv2.line(crop_img,start,end,[0,255,0],2)  
            
            if count_defects==0:
                cv2.putText(frame,"one",(50,50),cv2.FONT_HERSHEY_SIMPLEX,2,(0,0,255),2)
            elif count_defects==1:
                cv2.putText(frame,"Two",(50,50),cv2.FONT_HERSHEY_SIMPLEX,2,(0,0,255),2)
            elif count_defects==2:
                cv2.putText(frame,"THREE",(50,50),cv2.FONT_HERSHEY_SIMPLEX,2,(0,0,255),2) 
            elif count_defects==3:
                cv2.putText(frame,"FOUR",(50,50),cv2.FONT_HERSHEY_SIMPLEX,2,(0,0,255),2)
            elif count_defects==4:
                cv2.putText(frame,"FIVE",(50,50),cv2.FONT_HERSHEY_SIMPLEX,2,(0,0,255),2)  
            else:
                pass
    except:
        pass
    cv2.imshow("Gesture",frame)
    all_image=np.hstack((drawing,crop_img))
    cv2.imshow("contour ",all_image)
    
    if cv2.waitKey(10)==ord('q'):
        break
        
cap.release()
cv2.destroyAllWindows()
                
                
        
                
                    