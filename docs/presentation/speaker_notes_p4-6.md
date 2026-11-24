# 簡報講稿：第 4–6 頁（Current Progress、Application Scenarios）

對應 `Intelligent_Video_Analytics_proposal.pdf`。每頁約 40–60 秒。

## 上台前要修的地方
- **第 4 頁**
  - 「[N]」填 7 支（6 支網路事故影片＋1 支自錄路口影片）。
  - 「BoT-SoRT」改成「BoT-SORT」。
  - Reasoning、Alerts 由「starting」改成「first version working」：事故、急煞、掉落物規則與文字警示都已在運作。
- **第 5 頁**
  - 左側說明與右側方塊錯位：「real-time」那一列才寫「currently runs on recorded videos」。
  - 「plannes」改成「planned」。
  - 救護車、動物已實作並測試（尚未用真實影片驗證），應放在「In progress」，不是「Not yet done」。

## 第 4 頁：Current Progress（已完成）
> Here's where we are now. For input, we collected seven videos: six crash videos from online sources and one intersection video we recorded ourselves.
>
> For detection and tracking, YOLO11 with BoT-SORT is running on these videos. It boxes cars, buses, scooters and pedestrians, and keeps the same ID on each one. Even when a vehicle passes behind a lamp pole, we keep its box.
>
> On top of that, we have a first version of the reasoning rules: hard braking, accidents, and objects that fall onto the road. Every event produces a text alert with its direction.
>
> On a normal-traffic video, we cut false alarms from 38 down to 4.

## 第 5 頁：Current Progress（進行中／未完成）
> That's what's working. Now, what's still in progress?
>
> Ambulance detection: we detect flashing red and blue roof lights and report the direction the vehicle is coming from. So far we've only tested it on simulated footage.
>
> Animal detection: the model already recognizes dogs, cats and cows. We tested it on public photos, and the next step is real road videos.
>
> Voice alerts: right now the alerts are text. Voice output is next.
>
> And real-time: the system currently runs on recorded videos. Running it on a live camera is our future work.

## 第 6 頁：Application Scenarios
> Finally, here's how this would be used. There are three scenarios.
>
> Scenario A: an emergency vehicle is approaching. Drivers get told which direction it's coming from, so they can make way before it arrives.
>
> Scenario B: an accident at an intersection. Drivers who haven't reached the intersection yet find out about it early, so they can slow down or take another route. This is exactly the problem we started with: drivers don't know what's ahead.
>
> Scenario C: an animal or an obstacle on the road, such as a stray dog or cargo that fell off a truck. The system boxes it and warns drivers before they reach it.

## 小技巧
- 講 Scenario B 時呼應第 2 頁的選題動機（駕駛到路口前不知道前方狀況）。
- 時間允許的話，在第 4 頁放一段警示影片（撞樹事故或卡車掉落物，截圖見 `docs/images/`）。
